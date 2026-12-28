import math

import numpy as np

import simlib as S

V_TAU, V_TAU_SLOW = 0.03, 0.1
PUSHED = (0.15, 0.30)
ATT_KP, ATT_KI = 0.5, 0.02
ATT_GATE = 0.15
G0 = 9.81


def rot_rp(r, p):
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Attitude:
    CAL_N = 400

    def __init__(self):
        self.q, self.bias, self.cal, self.ready = np.array([1.0, 0, 0, 0]), np.zeros(3), [], False

    def calibrate(self, gyro, acc):
        self.cal.append(np.r_[gyro, acc])
        if len(self.cal) > self.CAL_N:
            self.cal.pop(0)

    def start(self):
        if self.cal:
            c = np.mean(self.cal, 0)
            self.bias, a = c[:3], c[3:]
            r, p = math.atan2(a[1], a[2]), math.atan2(-a[0], math.hypot(a[1], a[2]))
            cr, sr, cp, sp = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2)
            self.q = np.array([cr * cp, sr * cp, cr * sp, -sr * sp])
        self.ready = True

    def update(self, gyro, acc, dt):
        w = gyro - self.bias
        n = float(np.linalg.norm(acc))
        k = max(0.0, 1.0 - abs(n / G0 - 1.0) / ATT_GATE) if n > 1e-6 else 0.0
        if k > 0:
            v = _qmat(self.q)[2]
            e = np.cross(acc / n, v) * k
            self.bias -= ATT_KI * e * dt
            w = w + ATT_KP * e
        self.q = self.q + 0.5 * _qmul(self.q, np.r_[0.0, w]) * dt
        self.q /= np.linalg.norm(self.q)
        return _qmat(self.q)


class Estimator:
    def __init__(self):
        self.att = Attitude()
        self.prev = None
        self.v = np.zeros(2)
        self.v_slow = np.zeros(2)
        self.r = self.pitch = self.wr = self.wp = self.yaw = 0.0
        self.p = np.zeros(3)
        self.v3 = np.zeros(3)
        self.R = np.eye(3)
        self.feet = None
        self.q = None

    def tilt(self):
        return math.degrees(max(abs(self.r), abs(self.pitch)))

    def update(self, sens, dt, stance):
        q = np.asarray(sens['q'], float)
        if not self.att.ready:
            self.att.start()
        R = self.att.update(np.asarray(sens['gyro'], float), np.asarray(sens['acc'], float), dt)
        gyro = np.asarray(sens['gyro'], float) - self.att.bias
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        yaw = math.atan2(R[1, 0], R[0, 0])
        Rb = rot_rp(roll, pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        self.R, self.yaw, self.q = Rz @ Rb, yaw, q
        feet = {}
        for i, l in enumerate(S.LEGS):
            b, h, tin = q[i * 3:i * 3 + 3]
            feet[l] = S.H[l] + S.fk(l, b, h, float(S.tout_of(tin)))
        if self.prev is not None:
            vs = []
            for l in S.LEGS:
                if stance.get(l):
                    df = (feet[l] - self.prev[l]) / dt
                    vb = -df - np.cross(gyro, feet[l])
                    vs.append(Rb @ vb)
            if vs:
                self.v3 += (np.mean(vs, 0) - self.v3) * min(1.0, dt / V_TAU)
                self.v = self.v3[:2]
                self.v_slow = self.v_slow + (self.v - self.v_slow) * min(1.0, dt / V_TAU_SLOW)
            zs = [-(Rb @ feet[l])[2] + S.R_FOOT for l in S.LEGS if stance.get(l)]
            if zs:
                self.p[2] = float(np.mean(zs))
            self.p[:2] += (Rz @ self.v3)[:2] * dt
        self.prev = self.feet = feet
        self.r, self.pitch, self.wr, self.wp = roll, pitch, gyro[0], gyro[1]
        return self


KP_ST = 1.0
CP_MARGIN = 0.06
TAU_EVERY_TICK = True
CALM_V, CALM_T = 0.06, 0.6


class Balancer:
    def __init__(self, props, solver, est):
        import mpc as M
        self.M, self.est, self.solver = M, est, solver
        self.c_off = np.array(props['c'], float)
        self.h_com = 0.4 + S.R_FOOT + self.c_off[2]
        self.t_mpc, self.f = 1e9, np.zeros((4, 3))
        self.calm, self.steps, self.yaw_ref = 0.0, 0, None
        self.ff = np.zeros(12)
        self.Gm = [np.zeros((3, 3))] * 4
        solver.drain()

    def capture_margin(self):
        e = self.est
        c = (e.R @ self.c_off)[:2] + np.zeros(2)
        cp = c + (np.array([[math.cos(e.yaw), -math.sin(e.yaw)], [math.sin(e.yaw), math.cos(e.yaw)]]) @ e.v) * math.sqrt(self.h_com / 9.81)
        pts = np.array([(e.R @ e.feet[l])[:2] for l in S.LEGS])
        hull = pts[[0, 1, 2, 3]]
        m = 1e9
        for i in range(4):
            a, b = hull[i], hull[(i + 1) % 4]
            t = b - a
            n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            n = n if n @ (pts.mean(0) - a) > 0 else -n
            m = min(m, float(n @ (cp - a)))
        return m

    def step(self, gait, want, dt):
        M, e = self.M, self.est
        self.h_com = gait.h + S.R_FOOT + self.c_off[2]
        f = self.solver.poll()
        if f is not None:
            self.f = f
        if not gait.on:
            if self.capture_margin() < CP_MARGIN:
                gait.recover()
                self.steps += 1
                self.calm = 0.0
        elif gait.recovering and not gait.stopping:
            self.calm = self.calm + dt if np.linalg.norm(e.v) < CALM_V and max(abs(e.r), abs(e.pitch)) < math.radians(2.5) else 0.0
            if self.calm > CALM_T:
                gait.stop()
        q = gait.step(dt, want, e)
        if not gait.on:
            gait.recovering = False
        cmd = gait.cmd if gait.on else np.zeros(3)
        if self.yaw_ref is None or abs(cmd[2]) > 1e-3:
            self.yaw_ref = e.yaw
        self.t_mpc += dt
        if self.t_mpc >= M.DT_MPC - 1e-9:
            self.t_mpc = 0.0
            com = e.p + e.R @ self.c_off
            w = e.R @ np.array([e.wr, e.wp, 0.0])
            cy, sy = math.cos(e.yaw), math.sin(e.yaw)
            vw = np.array([cy * cmd[0] - sy * cmd[1], sy * cmd[0] + cy * cmd[1], 0.0])
            x0 = np.r_[e.r, e.pitch, e.yaw, com, w, np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ e.v3, -9.81]
            xr = np.zeros((M.HORIZON, 13))
            for k in range(M.HORIZON):
                t = (k + 1) * M.DT_MPC
                xr[k] = np.r_[0, 0, self.yaw_ref + cmd[2] * t, com[0] + vw[0] * t, com[1] + vw[1] * t, self.h_com, 0, 0, cmd[2], vw, -9.81]
            r = np.array([e.R @ (e.feet[l] - self.c_off) for l in S.LEGS])
            ct = np.array([[1.0 if (not gait.on) or (gait.ph + k * M.DT_MPC / gait.T + G_PHASE[l]) % 1 < gait.duty else 0.0
                            for l in S.LEGS] for k in range(M.HORIZON)])
            self.Gm = [M.torque_map(l, e.q[i * 3:i * 3 + 3], e.R) for i, l in enumerate(S.LEGS)]
            self.solver.submit(x0, xr, r, ct, e.yaw, self.Gm)
        st = gait.stance()
        kp, kd, ff = np.ones(12), np.ones(12), np.zeros(12)
        for i, l in enumerate(S.LEGS):
            if st[l]:
                kp[i * 3:i * 3 + 3] = kd[i * 3:i * 3 + 3] = KP_ST
                G_ = M.torque_map(l, e.q[i * 3:i * 3 + 3], e.R) if TAU_EVERY_TICK else self.Gm[i]
                ff[i * 3:i * 3 + 3] = G_ @ self.f[i] / S.N
        self.ff = ff
        return q, kp, kd, ff


G_PHASE = dict(FR=0.0, BL=0.0, FL=0.5, BR=0.5)
