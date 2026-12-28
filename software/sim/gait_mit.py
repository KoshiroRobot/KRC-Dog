import math

import numpy as np

import balance as B
import mpc as M
import simlib as S

DT = 0.005
PHASE = {'FR': 0.0, 'FL': 0.5, 'BL': 0.0, 'BR': 0.5}
N2 = S.N ** 2

DEFAULT = dict(
    gait='trot', T=0.45, duty=0.5, lift=0.06, h=0.40, dx=None, sy=None, gff=0.0,
    kp_sw=(700.0, 700.0, 150.0), kd_sw=(7.0, 7.0, 7.0), kd_st=(7.0, 7.0, 7.0), kdj_st=0.2,
    kpj_sw=0.0, kdj_sw=0.0, kpj_st=0.0, sw_scale=1.0,
    ramp=0.5, mpc_timeout=0.060, vmax_dps=384.0,
    stop_v=0.05, stop_tmax=2.0, settle_min=0.3, settle_max=1.0, settle_tilt=1.0, settle_dz=0.005,
)
UNITREE_SW = dict(kp_sw=(400.0, 400.0, 400.0), kd_sw=(10.0, 10.0, 10.0), kpj_sw=3.0, kdj_sw=2.0)


def bez(a, b, t):
    return a + (b - a) * (t ** 3 + 3 * t * t * (1 - t))


def bez_d(a, b, t):
    return (b - a) * 6 * t * (1 - t)


class MitTrot:
    ROW_KIND = 4.0
    def __init__(self, props, P=None, solver=None):
        self.props = props
        self.P = dict(DEFAULT, **(P or {}))
        P = self.P
        c = np.array(props['c'], float)
        if P['dx'] is None:
            P['dx'] = float(c[0])
        if P['sy'] is None:
            P['sy'] = float(c[1])
        self.c_off = np.array([P['dx'], P['sy'], c[2]])
        pm = dict(props, c=self.c_off.tolist())
        self.solver = solver or M.Inline(pm)
        self.solver.drain()
        self.att = B.Attitude()
        self.est = B.Estimator()
        self.kp0, self.kd0 = 12.0, 0.15
        self.h_com = P['h'] + S.R_FOOT + self.c_off[2]
        self.nom = {l: np.array([P['dx'], S.SIDE[l] * S.D_OFF + P['sy'], 0.0]) for l in S.LEGS}
        self.reset()

    def reset(self):
        self.ph, self.it = 0.0, 0
        self.cmd, self.want = np.zeros(3), np.zeros(3)
        self.f = np.zeros((4, 3))
        self.f_age = 0.0
        self.stage, self.u = 'enter', 0.0
        self.t_halt, self.slow, self.t_settle, self.quick = 0.0, False, 0.0, False
        self.gait = 'stand'
        self.first = True
        self.contact = {l: True for l in S.LEGS}
        self.first_swing = {l: True for l in S.LEGS}
        self.pw = {l: None for l in S.LEGS}
        self.vw = {l: np.zeros(3) for l in S.LEGS}
        self.p0 = {l: None for l in S.LEGS}
        self.pf = {l: None for l in S.LEGS}
        self.swing_rem = {l: 0.0 for l in S.LEGS}
        self.wpd = np.zeros(2)
        self.stand_traj = None
        self.rpy_int, self.rpy_comp = np.zeros(2), np.zeros(2)
        self.q_prev = None
        self.tgt = None
        self.q_hold = None
        self.kpl = np.full(12, self.kp0)
        self.kdl = np.full(12, self.kd0)
        self.ff = np.zeros(12)
        self.halt, self.frozen, self.vs, self.why = False, False, 1.0, ''
        self.fmax = 0.0
        self.started = True
        self.feet, self.up0 = None, None
        self.sw_err, self.land_err, self.last_pD = 0.0, [], {l: None for l in S.LEGS}
        self.sub_it, self.ans_lag = [], []

    def stop(self):
        self.halt = True

    def abort(self, why):
        self.halt, self.slow, self.quick, self.why = True, True, True, why
        if self.stage != 'run' or self.gait != 'trot':
            self._to_exit(self.q_prev if self.q_prev is not None else self.tgt, why)

    def stopped(self):
        return self.frozen

    def tilt_deg(self):
        return math.degrees(max(abs(self.est.r), abs(self.est.pitch)))

    def stance(self):
        return dict(self.contact)

    def row(self):
        e = self.est
        v = np.array([[math.cos(e.yaw), -math.sin(e.yaw)], [math.sin(e.yaw), math.cos(e.yaw)]]) @ e.v3[:2]
        return np.r_[self.ROW_KIND, self.ph, [0.0 if self.contact[l] else 1.0 for l in S.LEGS], self.f[:, 2], v, math.degrees(e.r), math.degrees(e.pitch), 0.0, 0.0]

    def _contact_at(self, l, ph):
        if self.gait == 'stand':
            return True
        return ((ph - PHASE[l]) % 1.0) < self.P['duty']

    def _swing_state(self, l):
        if self.gait == 'stand':
            return 0.0
        x = (self.ph - PHASE[l]) % 1.0
        d = self.P['duty']
        return 0.0 if x < d else (x - d) / (1 - d)

    def tick(self, sens, want=(0, 0, 0)):
        P, e = self.P, self.est
        q = np.asarray(sens['q'], float)
        if self.tgt is None:
            self.tgt = q.copy()
        qd = np.zeros(12) if self.q_prev is None else np.radians((q - self.q_prev) / DT)
        self.q_prev = q.copy()
        e.att = self.att
        e.update(dict(q=q, gyro=np.asarray(sens['gyro'], float), acc=np.asarray(sens['acc'], float)), DT, self.contact)
        gyro = np.asarray(sens['gyro'], float) - self.att.bias
        R, yaw = e.R, e.yaw
        cy, sy_ = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cy, -sy_, 0], [sy_, cy, 0], [0, 0, 1]])
        vworld = Rz @ e.v3
        pos = e.p.copy()

        want = np.zeros(3) if self.halt else np.asarray(want, float)
        self.cmd = self.cmd * 0.9 + want * 0.1
        vx, vy, wz = self.cmd
        v_des_world = R @ np.array([vx, vy, 0.0])
        yaw_des = yaw + DT * wz

        if self.stage == 'run' and self.gait == 'trot':
            ph0 = self.ph
            self.ph = (self.ph + DT / P['T']) % 1.0
            if self.halt:
                self.t_halt += DT
                if not self.slow and ((float(np.linalg.norm(vworld[:2])) < P['stop_v'] and float(np.linalg.norm(self.cmd)) < 0.005) or self.t_halt >= P['stop_tmax']):
                    self.slow = True
                if self.slow:
                    for b in (0.0, 0.5):
                        if (ph0 - b) % 1 > (self.ph - b) % 1:
                            self.gait, self.stage, self.t_settle = 'stand', 'settle', 0.0
                            self.stand_traj = np.r_[pos[:2], yaw]
                            break
        elif self.stage == 'run' and self.halt and self.gait == 'stand':
            self._to_exit(q, '')
        elif self.stage == 'settle':
            self.t_settle += DT
            calm = math.degrees(max(abs(e.r), abs(e.pitch))) < P['settle_tilt'] and abs(pos[2] - (P['h'] + S.R_FOOT)) < P['settle_dz']
            if self.quick or (self.t_settle >= P['settle_min'] and calm) or self.t_settle >= P['settle_max']:
                self._to_exit(q, self.why)

        f = self.solver.poll()
        if f is not None:
            if not np.isfinite(f).all():
                self._to_exit(q, 'MPC の答えが NaN')
            else:
                self.f, self.f_age = np.array(f, float), 0.0
                if self.sub_it:
                    self.ans_lag.append((self.it - self.sub_it.pop(0)) * DT)
                self.fmax = max(self.fmax, float(np.abs(self.f).max()))
        else:
            self.f_age += DT
        if self.stage in ('enter', 'run', 'settle') and self.it > 0 and self.f_age > P['mpc_timeout']:
            self._to_exit(q, 'MPC の答えが %.0f ms 来ない' % (self.f_age * 1000))

        if abs(vworld[0]) > 0.2:
            self.rpy_int[1] += DT * (0.0 - e.pitch) / vworld[0]
        if abs(vworld[1]) > 0.1:
            self.rpy_int[0] += DT * (0.0 - e.r) / vworld[1]
        self.rpy_int = np.clip(self.rpy_int, -0.25, 0.25)
        self.rpy_comp = np.array([vworld[1] * self.rpy_int[0], vworld[0] * self.rpy_int[1]])

        pfoot = {l: pos + R @ e.feet[l] for l in S.LEGS}
        if self.gait != 'stand':
            self.wpd += DT * v_des_world[:2]
        if self.first:
            self.wpd = pos[:2].copy()
            self.stand_traj = np.r_[pos[:2], yaw]
            for l in S.LEGS:
                self.p0[l], self.pf[l], self.pw[l] = pfoot[l].copy(), pfoot[l].copy(), pfoot[l].copy()
            self.first = False

        Tst, Tsw = P['duty'] * P['T'], (1 - P['duty']) * P['T']
        for l in S.LEGS:
            if self.first_swing[l]:
                self.swing_rem[l] = Tsw
            else:
                self.swing_rem[l] -= DT
            pr = S.H[l] + self.nom[l]
            a = wz * Tst / 2
            Rzt = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            Pf = pos + R @ (Rzt @ pr + np.array([vx, vy, 0.0]) * self.swing_rem[l])
            zc = pos[2]
            pfx = vworld[0] * 0.5 * Tst + 0.03 * (vworld[0] - v_des_world[0]) + (0.5 * zc / 9.81) * (vworld[1] * wz)
            pfy = vworld[1] * 0.5 * Tst + 0.03 * (vworld[1] - v_des_world[1]) + (0.5 * zc / 9.81) * (-vworld[0] * wz)
            Pf[0] += float(np.clip(pfx, -0.3, 0.3))
            Pf[1] += float(np.clip(pfy, -0.3, 0.3))
            Pf[2] = S.R_FOOT - 0.003
            self.pf[l] = Pf

        n_every = int(round(M.DT_MPC / DT))
        if self.it >= 1 and (self.it - 1) % n_every == 0 and self.stage != 'done':
            self._submit(e, pos, yaw, yaw_des, v_des_world, wz, gyro, R, Rz)
        self.it += 1

        sw = {l: self._swing_state(l) for l in S.LEGS}
        new_contact = {l: not (sw[l] > 0) for l in S.LEGS}
        Kp_sw = np.diag(P['kp_sw']) * P['sw_scale']
        Kd_sw = np.diag(P['kd_sw']) * P['sw_scale']
        Kd_st = np.diag(P['kd_st'])
        ff = np.zeros(12)
        q1 = self.tgt.copy()
        kp = np.zeros(12)
        kd = np.zeros(12)
        u = self.u
        self.sw_err = 0.0
        for i, l in enumerate(S.LEGS):
            qi = q[3 * i:3 * i + 3]
            J = M.jacobian(l, qi)
            p = S.fk(l, qi[0], qi[1], float(S.tout_of(qi[2])))
            v = J @ qd[3 * i:3 * i + 3]
            if sw[l] > 0:
                if self.first_swing[l]:
                    self.first_swing[l] = False
                    self.p0[l] = pfoot[l].copy()
                s = sw[l]
                p0, pf = self.p0[l], self.pf[l]
                pw = bez(p0, pf, s)
                vw = bez_d(p0, pf, s) / Tsw
                if s < 0.5:
                    pw[2] = bez(p0[2], p0[2] + P['lift'], s * 2)
                    vw[2] = bez_d(p0[2], p0[2] + P['lift'], s * 2) * 2 / Tsw
                else:
                    pw[2] = bez(p0[2] + P['lift'], pf[2], s * 2 - 1)
                    vw[2] = bez_d(p0[2] + P['lift'], pf[2], s * 2 - 1) * 2 / Tsw
                self.pw[l], self.vw[l] = pw, vw
                pD = R.T @ (pw - pos) - S.H[l]
                vD = R.T @ (vw - vworld)
                F = Kp_sw @ (pD - p) + Kd_sw @ (vD - v)
                self.sw_err = max(self.sw_err, float(np.linalg.norm(pD - p)))
                self.last_pD[l] = pD
                kp[3 * i:3 * i + 3] = P['kpj_sw'] / N2
                kd[3 * i:3 * i + 3] = P['kdj_sw'] / N2
            else:
                self.first_swing[l] = True
                if not self.contact[l] and self.last_pD[l] is not None:
                    self.land_err.append(float(np.linalg.norm(self.last_pD[l] - p)))
                pD = R.T @ (self.pw[l] - pos) - S.H[l]
                vD = R.T @ (self.vw[l] - vworld)
                F = Kd_st @ (vD - v) - R.T @ self.f[i]
                kp[3 * i:3 * i + 3] = P['kpj_st'] / N2
                kd[3 * i:3 * i + 3] = P['kdj_st'] / N2
            ff[3 * i:3 * i + 3] = J.T @ F / S.N
            try:
                q1[3 * i:3 * i + 3] = S.ik(l, pD, check=False)[:3]
            except S.Unreachable:
                pass
        self.contact = new_contact

        if self.stage == 'enter':
            self.u = u = min(1.0, self.u + DT / P['ramp'])
            w = S.minjerk(u)
            q1 = self.tgt.copy()
            kp = self.kp0 * (1 - w) + kp * w
            kd = self.kd0 * (1 - w) + kd * w
            ff = ff * w
            if u >= 1.0:
                self.stage = 'run'
                self.gait = P['gait']
                self.stand_traj = np.r_[pos[:2], yaw]
                self.wpd = pos[:2].copy()
        elif self.stage in ('exit', 'done'):
            if self.stage == 'exit':
                self.u = u = max(0.0, self.u - DT / P['ramp'])
                if u <= 0.0:
                    self.stage, self.frozen = 'done', True
            w = S.minjerk(self.u)
            q1 = self.q_hold.copy()
            kp = self.kp0 * (1 - w) + kp * w
            kd = self.kd0 * (1 - w) + kd * w
            ff = ff * w
        vm = P['vmax_dps'] * DT
        q1 = self.tgt + np.clip(q1 - self.tgt, -vm, vm)
        self.tgt, self.ff, self.kpl, self.kdl = q1, ff, kp, kd
        return dict(tgt=q1, tgtv=np.zeros(12), kp=kp, kd=kd, ff=ff, on=True)

    def _to_exit(self, q, why):
        if self.stage in ('exit', 'done'):
            return
        if self.stage == 'enter':
            pass
        self.stage, self.halt, self.why = 'exit', True, why
        self.gait = 'stand'
        self.q_hold = np.asarray(q, float).copy()

    def _submit(self, e, pos, yaw, yaw_des, v_des_world, wz, gyro, R, Rz):
        H_ = M.HORIZON
        com = pos + R @ self.c_off
        x0 = np.r_[e.r, e.pitch, yaw, com, R @ gyro, Rz @ e.v3, -9.81]
        xr = np.zeros((H_, 13))
        cxy = (Rz @ np.r_[self.c_off[:2], 0.0])[:2]
        if self.gait == 'stand':
            st = self.stand_traj
            for k in range(H_):
                xr[k] = np.r_[0.0, 0.0, st[2], st[0] + cxy[0], st[1] + cxy[1], self.h_com, 0, 0, 0, 0, 0, 0, -9.81]
        else:
            xs, ys = self.wpd
            xs = min(max(xs, pos[0] - 0.1), pos[0] + 0.1)
            ys = min(max(ys, pos[1] - 0.1), pos[1] + 0.1)
            self.wpd = np.array([xs, ys])
            for k in range(H_):
                y_k = yaw if k == 0 else xr[k - 1, 2] + M.DT_MPC * wz
                x_k = xs if k == 0 else xr[k - 1, 3] - cxy[0] + M.DT_MPC * v_des_world[0]
                yy_k = ys if k == 0 else xr[k - 1, 4] - cxy[1] + M.DT_MPC * v_des_world[1]
                xr[k] = np.r_[self.rpy_comp[0], self.rpy_comp[1], y_k, x_k + cxy[0], yy_k + cxy[1], self.h_com, 0, 0, wz, v_des_world[0], v_des_world[1], 0, -9.81]
        r = np.array([R @ (e.feet[l] - self.c_off) for l in S.LEGS])
        ct = np.array([[1.0 if self._contact_at(l, self.ph + (k + 1) * M.DT_MPC / self.P['T']) else 0.0 for l in S.LEGS] for k in range(H_)])
        if not (getattr(self.solver, 'busy', False) and not getattr(self.solver, 'block', True)):
            self.sub_it.append(self.it)
        self.solver.submit(x0, xr, r, ct, yaw)
