import math

import numpy as np

import simlib as S

RAMP = np.array([1.0, 1.0, 2.0])
TAU = 0.12
VMAX = dict(fwd=0.5, back=0.3, side=0.3, turn=0.8)
PHASE = dict(FR=0.0, BL=0.0, FL=0.5, BR=0.5)
SWING_LEVEL, ATT_MAX = 'pushed', 20.0
K_STEP, STEP_MAX = 0.2, 0.25
RECOVER_T = 0.45
H0, DX0 = 0.400, -0.0126
H_LIM, DX_LIM = (0.280, 0.430), (-0.060, 0.040)
SY_LIM = (-0.030, 0.030)
LEAN_V = 0.075
DY_LIM = (0.0, 0.100)
POSE_V = (0.06, 0.03)


class SoftLift:
    A, R_END = 50.0, 0.010

    def __init__(self, lift, Ts, va, zc):
        self.key, self.lift, self.Ts = (lift, Ts, va, zc), lift, Ts
        lo, hi = va, float(np.sqrt(lift * self.A / 1.5 / 1.125))
        if self.plan(hi, va, zc) > Ts:
            raise ValueError('足上げ %.0f mm・%.0f ms では、床から %.1f mm を %.2f m/s で下ろせない' % (lift * 1e3, Ts * 1e3, zc * 1e3, va))
        for _ in range(60):
            V = (lo + hi) / 2
            lo, hi = (V, hi) if self.plan(V, va, zc) > Ts else (lo, V)
        self.V = hi
        self.plan(hi, va, zc)

    def plan(self, V, va, zc):
        r, r2 = 1.5 * V / self.A, 1.5 * (V - va) / self.A
        h1 = (self.lift - 1.125 * V * r) / V
        h2 = max(0.0, (self.lift - zc - 0.625 * V * r - (V + va) / 2 * r2) / V)
        h3 = max(0.0, (zc - va * self.R_END / 2) / va)
        self.seg = [(r, 0.0, V), (h1, V, V), (2 * r, V, -V), (h2, -V, -V), (r2, -V, -va), (h3, -va, -va), (self.R_END, -va, 0.0)]
        return sum(x[0] for x in self.seg)

    def __call__(self, s):
        t, z = s * self.Ts, 0.0
        for d, a, b in self.seg:
            u = min(1.0, t / d) if d > 0 else 1.0
            z += a * d * u + (b - a) * d * (u ** 3 - u ** 4 / 2)
            t -= d
            if t <= 0:
                break
        return max(0.0, z)


def clip_cmd(vx, vy, wz):
    a = np.array([vx / (VMAX['fwd'] if vx >= 0 else VMAX['back']), vy / VMAX['side'], wz / VMAX['turn']])
    return np.array([vx, vy, wz]) / max(1.0, float(np.linalg.norm(a)))


class Trot:
    def __init__(self, T=0.6, duty=0.6, lift=0.04, h=H0, dx=DX0, run=True, dy=0.0, sy=0.0):
        self.T, self.duty, self.lift, self.h = T, duty, lift, h
        self.T0 = T
        self.dx, self.h_want, self.dx_want = dx, h, dx
        self.dy = self.dy_want = dy
        self.dyf = self.dyf_want = 0.0
        self.dy_v = None
        self.lift_want = None
        self.lift_n = 1.0
        self.back, self.lb = None, 0.0
        self.lean, self.le = None, [0.0, 0.0]
        self.soft_want = 'keep'
        self.sx = None
        self.set_want = None
        self.soft, self._sl = None, None
        self.sy = self.sy_want = sy
        self.ref = {l: np.array([dx, S.SIDE[l] * (S.D_OFF - dy) + sy, -h]) for l in S.LEGS}
        self.home = self.ref
        self.est, self.recovering, self.push_w = None, False, 0.0
        self.start()
        self.on = run

    def start(self):
        self.on, self.stopping = True, False
        self.T = self.T0
        self.ph, self.lift_k, self.zero_t = 0.0, 0.0, 0.0
        self.cmd, self.ramp, self.le = np.zeros(3), np.zeros(3), [0.0, 0.0]
        self.lb = 0.0
        if not hasattr(self, 'feet'):
            self.feet = {l: self.ref[l].copy() for l in S.LEGS}
        self.up0 = {l: self.feet[l][:2].copy() for l in S.LEGS}
        self.goal = {l: self.home[l].copy() for l in S.LEGS}

    def set_pose(self, h=None, dx=None, dy=None, sy=None, dyf=None):
        if dy is not None:
            self.dy_want = float(np.clip(dy, *DY_LIM))
            self.dyf_want = float(np.clip(self.dyf_want, -self.dy_want, DY_LIM[1] - self.dy_want))
        if dyf is not None:
            self.dyf_want = float(np.clip(dyf, -self.dy_want, DY_LIM[1] - self.dy_want))
        if h is not None:
            self.h_want = float(np.clip(h, *H_LIM))
        if dx is not None:
            self.dx_want = float(np.clip(dx, *DX_LIM))
        if sy is not None:
            self.sy_want = float(np.clip(sy, *SY_LIM))

    def pose_step(self, dt):
        dh = float(np.clip(self.h_want - self.h, -POSE_V[0] * dt, POSE_V[0] * dt))
        dd = float(np.clip(self.dx_want - self.dx, -POSE_V[1] * dt, POSE_V[1] * dt))
        ds = float(np.clip(self.sy_want - self.sy, -POSE_V[1] * dt, POSE_V[1] * dt))
        if self.on and self.in_moving():
            if self.dy_v is None:
                self.dy, self.dyf = self.dy_want, self.dyf_want
            else:
                m = self.dy_v * dt
                self.dy += float(np.clip(self.dy_want - self.dy, -m, m))
                self.dyf += float(np.clip(self.dyf_want - self.dyf, -m, m))
            for l in S.LEGS:
                self.ref[l][1] = S.SIDE[l] * (S.D_OFF - self.dy - (self.dyf if l[0] == 'F' else 0.0)) + self.sy
        if not dh and not dd and not ds:
            return
        self.h, self.dx, self.sy = self.h + dh, self.dx + dd, self.sy + ds
        for l in S.LEGS:
            self.ref[l][0], self.ref[l][2] = self.dx, -self.h
            self.ref[l][1] += ds
            if not self.on:
                self.feet[l][0] += dd
                self.feet[l][1] += ds
                self.feet[l][2] = -self.h

    def in_moving(self):
        return self.dy != self.dy_want or self.dyf != self.dyf_want

    def recover(self):
        feet = {l: self.feet[l].copy() for l in S.LEGS}
        self.start()
        self.feet, self.up0 = feet, {l: feet[l][:2].copy() for l in S.LEGS}
        self.ph, self.lift_k, self.recovering = self.duty, 1.0, True
        self.T = RECOVER_T

    def stance(self):
        return {l: (not self.on) or (self.ph + PHASE[l]) % 1 < self.duty for l in S.LEGS}

    def stop(self):
        if self.on and not self.stopping:
            self.stopping, self.zero_t = True, 0.0

    def vel_at(self, l, p):
        q = S.H[l] + p
        return np.array([self.cmd[0] - self.cmd[2] * q[1], self.cmd[1] + self.cmd[2] * q[0]])

    def lean_step(self, dt):
        for i in (0, 1):
            w = self.lean[i] * math.tanh(self.cmd[1 + i] / self.lean[2 + i]) if self.lean else 0.0
            self.le[i] += min(LEAN_V * dt, max(-LEAN_V * dt, w - self.le[i]))
        w = self.back[0] * math.tanh(max(0.0, -self.cmd[0]) / self.back[1]) if self.back else 0.0
        self.lb += min(LEAN_V * dt, max(-LEAN_V * dt, w - self.lb))

    def place(self, l, p):
        d = self.vel_at(l, p) * self.duty * self.T / 2
        if self.le[0] or self.le[1]:
            d[1] += -self.le[0] - self.le[1] if l[0] == 'F' else self.le[1]
        if self.lb:
            d[0] += self.lb
        return d

    def step(self, dt, want, est=None):
        self.est = est
        self.pose_step(dt)
        if est is not None:
            import balance as B
            self.push_w = float(np.clip((np.linalg.norm(est.v - self.cmd[:2]) - B.PUSHED[0]) / (B.PUSHED[1] - B.PUSHED[0]), 0, 1))
        if not self.on:
            return self.joints()
        T, duty = self.T, self.duty
        if self.set_want is not None and all((self.ph + PHASE[l]) % 1 < min(duty, self.set_want[1]) for l in S.LEGS):
            self.sx, self.duty, self.lift_want = self.set_want
            self.set_want, duty = None, self.duty
        if self.lift_want is not None and self.lift_want != self.lift and all((self.ph + PHASE[l]) % 1 < duty for l in S.LEGS):
            self.lift = self.lift_want
        if self.soft_want != 'keep' and all((self.ph + PHASE[l]) % 1 < duty for l in S.LEGS):
            self.soft, self.soft_want = self.soft_want, 'keep'
        want = np.zeros(3) if self.stopping else clip_cmd(*want)
        self.ramp = self.ramp + np.clip(want - self.ramp, -RAMP * dt, RAMP * dt)
        self.cmd = self.cmd + (self.ramp - self.cmd) * dt / TAU
        if self.stopping and not self.ramp.any() and np.abs(self.cmd).max() < 1e-3:
            self.cmd = np.zeros(3)
        self.lift_k = min(1.0, self.lift_k + dt / (T * self.lift_n))
        if self.lean or self.back or self.le[0] or self.le[1] or self.lb:
            self.lean_step(dt)
        still = self.stopping and not self.cmd.any() and not (self.le[0] or self.le[1] or self.lb)
        ph0, self.ph = self.ph, (self.ph + dt / T) % 1
        touched = False
        for l in S.LEGS:
            f = self.feet[l]
            a, b = (ph0 + PHASE[l]) % 1, (self.ph + PHASE[l]) % 1
            if b < duty:
                if a >= duty:
                    touched = True
                    f[:2] = self.goal[l][:2] + self.place(l, self.goal[l])
                    f[:2] -= self.vel_at(l, f) * b * T
                else:
                    f[:2] -= self.vel_at(l, f) * dt
                f[2] = -self.h
            else:
                if a < duty:
                    self.up0[l] = f[:2] - self.vel_at(l, f) * (duty - a) * T
                    self.goal[l] = self.ref[l].copy()
                s = (b - duty) / (1 - duty)
                s3, s4, s5 = s ** 3, s ** 4, s ** 5
                g = self.goal[l].copy()
                g[:2] += self.place(l, g)
                if est is not None:
                    import balance as B
                    w = self.push_w
                    off = K_STEP * (est.v_slow + w * (est.v - est.v_slow) - self.cmd[:2])
                    g[:2] += off * min(1.0, STEP_MAX / max(1e-9, float(np.linalg.norm(off))))
                w = -(1 - duty) * T
                v0, v1 = self.vel_at(l, np.append(self.up0[l], 0)), self.vel_at(l, g)
                if self.sx:
                    sx = self.sx
                    ge = g[:2] + v1 * (1 - sx) * (1 - duty) * T
                    if s <= sx:
                        u = s / sx
                        u3, u4, u5, w2 = u ** 3, u ** 4, u ** 5, w * sx
                        f[:2] = ((1 - 10 * u3 + 15 * u4 - 6 * u5) * self.up0[l] + (u - 6 * u3 + 8 * u4 - 3 * u5) * w2 * v0
                                 + (-4 * u3 + 7 * u4 - 3 * u5) * w2 * v1 + (10 * u3 - 15 * u4 + 6 * u5) * ge)
                    else:
                        f[:2] = ge - v1 * (s - sx) * (1 - duty) * T
                else:
                    f[:2] = ((1 - 10 * s3 + 15 * s4 - 6 * s5) * self.up0[l] + (s - 6 * s3 + 8 * s4 - 3 * s5) * w * v0
                             + (-4 * s3 + 7 * s4 - 3 * s5) * w * v1 + (10 * s3 - 15 * s4 + 6 * s5) * g[:2])
                if self.soft is None:
                    f[2] = -self.h + self.lift * self.lift_k * 64 * s3 * (1 - s) ** 3
                else:
                    k = (self.lift, (1 - duty) * T, *self.soft)
                    if self._sl is None or self._sl.key != k:
                        self._sl = SoftLift(*k)
                    f[2] = -self.h + self.lift_k * self._sl(s)
        if still:
            self.zero_t = 0.0 if self.in_moving() else self.zero_t + dt
            if self.zero_t >= 1.5 * T and touched:
                self.on = self.stopping = False
        return self.joints()

    def joints(self):
        out = []
        R = None
        if self.est is not None:
            import balance as B
            e = self.est
            lim = np.radians(ATT_MAX)
            k = 1.0 if SWING_LEVEL is True else (self.push_w if SWING_LEVEL == 'pushed' else 0.0)
            R = B.rot_rp(k * float(np.clip(e.r, -lim, lim)), k * float(np.clip(e.pitch, -lim, lim))) if k > 0 else None
        st = self.stance()
        for l in S.LEGS:
            f = self.feet[l] if R is None or st[l] else R.T @ (S.H[l] + self.feet[l]) - S.H[l]
            for k in range(13):
                try:
                    out += list(S.ik(l, f, check=False)[:3])
                    break
                except S.Unreachable:
                    f = np.array([f[0] * 0.95, f[1], f[2] * 0.97]) if k < 11 else self.ref[l]
        return np.array(out)
