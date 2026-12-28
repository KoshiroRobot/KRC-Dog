import math

import numpy as np

import balance as B
import gait as G
import mpc as M
import simlib as S

DT = 0.005
RR = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
PAIR = {'FR': 0, 'BL': 0, 'FL': 1, 'BR': 1}
PHASE = {'FR': 0.0, 'BL': 0.0, 'FL': 0.5, 'BR': 0.5}
KIND = ('body', 'hip', 'knee')

DEFAULT = dict(
    T=1.0, duty=0.6, lift=0.100, h=0.400, dx=-0.015, sy=0.0,
    kp_st=30.0, kd_st=0.15, kp_sw=30.0, kd_sw=0.15, g_tau=0.02,
    gff=0.5, vmc_kz=0.0, vmc_dz=0.0, vmc_kr=0.0, vmc_dr=0.0, vmc_kp=0.0, vmc_dp=0.0,
    ka=0.0, k_v=0.0, v_tau=0.2, vp_tau=0.05,
    td=0, td_thr=0.15, tdg=0.4, land_t=0.10,
    late_v=0.0, late_max=0.03,
    wait=0, wait_a=0.35, wait_max=0.15,
    soft_v=0.0, soft_z=0.015, sx=0.0,
    gap_c=0.0, gap_body=1.0, gap_hip=2.5, gap_knee=3.0, tau0=0.3,
    vmax_dps=384.0, ramp=0.5, ff_meas=1,
)


def level_R(r, p):
    return B.rot_rp(r, p)


class FbTrot:
    def __init__(self, props, P=None):
        self.props = props
        self.P = dict(DEFAULT, **(P or {}))
        self.W = props['m'] * 9.81
        self.c = np.array(props['c'], float)
        self.att = B.Attitude()
        self.reset()

    def calibrate(self, sens):
        g, a = RR.T @ np.asarray(sens['imu'][3:], float), RR.T @ np.asarray(sens['imu'][:3], float)
        self.att.calibrate(g, a)

    def reset(self):
        P = self.P
        self.ref = {l: np.array([P['dx'], S.SIDE[l] * S.D_OFF + P['sy'], -P['h']]) for l in S.LEGS}
        self.feet = {l: self.ref[l].copy() for l in S.LEGS}
        self.mode = {l: 'st' for l in S.LEGS}
        self.ph, self.lift_k, self.wait_t, self.waits = 0.0, 0.0, 0.0, 0
        self.cmd, self.want = np.zeros(3), np.zeros(3)
        self.v = np.zeros(3); self.vp = np.zeros(3); self.h_est = self.P['h']
        self.prevp = None
        self.fz = np.zeros(4); self.F = np.zeros((4, 3))
        self.up0 = {l: self.feet[l][:2].copy() for l in S.LEGS}
        self.upz = {l: 0.0 for l in S.LEGS}
        self.goal = {l: self.ref[l].copy() for l in S.LEGS}
        self.land = {l: None for l in S.LEGS}
        self.se_z = {l: 0.0 for l in S.LEGS}
        self.gw = {l: 1.0 for l in S.LEGS}
        self.kpl, self.kdl = np.full(12, self.P['kp_st']), np.full(12, self.P['kd_st'])
        self.tgt = None
        self.ff = np.zeros(12)
        self.r = self.pitch = 0.0
        self.gyro = np.zeros(3)
        self.td_early = self.td_late = 0
        self._sl = None
        self.started = False
        self.halt, self.frozen, self.vs = False, False, 1.0

    def start(self):
        self.att.start(); self.started = True

    def stance(self):
        return {l: self.mode[l] == 'st' for l in S.LEGS}

    def stop(self):
        self.halt = True

    def stopped(self):
        return (self.frozen and all(self.mode[l] == 'st' and self.land[l] is None and abs(self.feet[l][2] + self.P['h']) < 1e-4 for l in S.LEGS))

    def tilt_deg(self):
        return math.degrees(max(abs(self.r), abs(self.pitch)))

    def row(self):
        return np.r_[1.0, self.ph, [('st', 'sw', 'se').index(self.mode[l]) for l in S.LEGS], self.fz, self.vp[:2], math.degrees(self.r), math.degrees(self.pitch), self.td_early, self.td_late]

    def _estimate(self, sens, q):
        P = self.P
        gyro = RR.T @ np.asarray(sens['imu'][3:], float)
        acc = RR.T @ np.asarray(sens['imu'][:3], float)
        R = self.att.update(gyro, acc, DT)
        w = gyro - self.att.bias
        self.r = math.atan2(R[2, 1], R[2, 2]); self.pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        self.Rb = level_R(self.r, self.pitch)
        self.gyro = w
        p = {}; F = np.zeros((4, 3))
        iq = np.asarray(sens.get('iq', np.zeros(12)), float)
        for i, l in enumerate(S.LEGS):
            qi = q[3 * i:3 * i + 3]
            p[l] = S.fk(l, qi[0], qi[1], float(S.tout_of(qi[2])))
            J = M.jacobian(l, qi)
            tau = iq[3 * i:3 * i + 3] * S.KT[3 * i:3 * i + 3] * S.N
            try:
                F[i] = -np.linalg.solve(J.T, tau)
            except np.linalg.LinAlgError:
                F[i] = 0
        self.F = np.array([self.Rb @ f for f in F])
        self.fz = self.F[:, 2]
        a_w = self.Rb @ acc - np.array([0, 0, 9.81])
        self.v = self.v + a_w * DT
        if self.prevp is not None:
            vs, ws = np.zeros(3), 0.0
            for i, l in enumerate(S.LEGS):
                if self.mode[l] != 'st':
                    continue
                s = self._st_phase(l)
                tr = min(1.0, s / 0.2, (1 - s) / 0.2) if 0 <= s <= 1 else 0.0
                tr = max(tr, 0.0)
                if tr <= 0:
                    continue
                Pb = S.H[l] + p[l]
                dp = (p[l] - self.prevp[l]) / DT
                vs += tr * (self.Rb @ (-dp - np.cross(w, Pb))); ws += tr
            if ws > 0:
                k = min(1.0, DT / P['v_tau'])
                self.v += k * (vs / ws - self.v)
            zs = [-(self.Rb @ (S.H[l] + p[l]))[2] for l in S.LEGS if self.mode[l] == 'st']
            if zs:
                self.h_est += (float(np.mean(zs)) - S.R_FOOT * 0 - self.h_est) * min(1.0, DT / 0.05)
        self.vp = self.vp + (self.v - self.vp) * min(1.0, DT / P['vp_tau'])
        self.prevp = p
        self.pq = p

    def _st_phase(self, l):
        x = (self.ph + PHASE[l]) % 1
        return x / self.P['duty'] if x < self.P['duty'] else -1.0

    def tick(self, sens, want=(0, 0, 0)):
        P = self.P
        q = np.asarray(sens['q'], float)
        if self.tgt is None:
            self.tgt = q.copy()
        self._estimate(sens, q)
        T, duty = P['T'], P['duty']
        want = np.zeros(3) if self.halt else G.clip_cmd(*want)
        self.want = self.want + np.clip(want - self.want, -P['ramp'] * DT, P['ramp'] * DT)
        self.cmd = self.cmd + (self.want - self.cmd) * DT / 0.12
        self.lift_k = min(1.0, self.lift_k + DT / T)
        ph0 = self.ph; ph1 = ph0 + DT / T
        if self.frozen:
            ph1 = ph0
        elif self.halt and float(np.linalg.norm(self.cmd)) < 0.005:
            for off in (0.0, 0.5):
                b = (duty - off) % 1
                if (ph0 - b) % 1 > (ph1 - b) % 1:
                    ph1, self.frozen = ph0, True
        if P['wait'] and not self.frozen:
            for pair, off in ((0, 0.0), (1, 0.5)):
                b = (duty - off) % 1
                if (ph0 - b) % 1 > (ph1 - b) % 1 or (ph0 % 1 < b <= ph1 % 1):
                    other = [l for l in S.LEGS if PAIR[l] != pair]
                    ok = all(self.mode[l] == 'st' for l in other) and sum(max(0.0, self.fz[S.LEGS.index(l)]) for l in other) >= P['wait_a'] * self.W
                    if not ok and self.wait_t < P['wait_max']:
                        ph1 = ph0; self.wait_t += DT
                        if self.wait_t <= DT * 1.01:
                            self.waits += 1
                    else:
                        self.wait_t = 0.0
        self.ph = ph1 % 1
        Rb = self.Rb
        hk = P['ka']
        Rk = level_R(hk * self.r, hk * self.pitch)
        for i, l in enumerate(S.LEGS):
            f = self.feet[l]
            x = (self.ph + PHASE[l]) % 1
            x0 = (ph0 + PHASE[l]) % 1
            sched_st = x < duty
            m = self.mode[l]
            if m == 'st':
                if not sched_st and x0 < duty:
                    self.mode[l] = m = 'sw'
                    pl = Rk @ (S.H[l] + f) - S.H[l] if P['ka'] > 0 else f.copy()
                    f[:] = pl
                    self.up0[l] = pl[:2].copy(); self.upz[l] = pl[2] - self._ground_z(l)
                    self.goal[l] = self.ref[l].copy(); self.land[l] = None
                else:
                    f[:2] -= self._vel_at(l, f) * DT
                    if self.land[l] is not None:
                        z0, t = self.land[l]; t += DT; u = min(1.0, t / max(P['land_t'], 1e-3))
                        f[2] = z0 + (-P['h'] - z0) * (3 * u * u - 2 * u ** 3)
                        self.land[l] = None if u >= 1 else (z0, t)
                    else:
                        f[2] += float(np.clip(-P['h'] - f[2], -0.05 * DT, 0.05 * DT))
            if m in ('sw', 'se'):
                late = sched_st
                s = 1.0 if late else (x - duty) / (1 - duty)
                fzl = self.fz[i]
                if P['td'] and s >= 1 - P['tdg'] and fzl > P['td_thr'] * self.W:
                    self.td_early += int(not late)
                    self._to_stance(l, f, Rk); continue
                if late:
                    if P['td'] and P['late_v'] > 0:
                        if m == 'sw':
                            self.mode[l] = 'se'; self.se_z[l] = 0.0; self.td_late += 1
                        self.se_z[l] = min(P['late_max'], self.se_z[l] + P['late_v'] * DT)
                        f[:2] -= self._vel_at(l, f) * DT
                        f[2] = self._ground_z(l) - self.se_z[l]
                        if x > 0.5 * duty or (self.frozen and self.se_z[l] >= P['late_max'] - 1e-9):
                            self._to_stance(l, f, Rk)
                        continue
                    self._to_stance(l, f, Rk)
                    f[:2] -= self._vel_at(l, f) * DT
                    continue
                self._swing(l, f, s, Rk)
        q1 = self._joints(Rk)
        ff = self._vmc(q if P['ff_meas'] else q1)
        if P['gap_c'] > 0:
            gaps = np.array([P['gap_' + KIND[j % 3]] for j in range(12)])
            q1 = q1 + P['gap_c'] * gaps / 2 * np.tanh(ff * S.N / P['tau0'])
        vm = P['vmax_dps'] * DT
        q1 = self.tgt + np.clip(q1 - self.tgt, -vm, vm)
        st = self.stance()
        kp = np.array([P['kp_st'] if st[S.LEGS[j // 3]] else P['kp_sw'] for j in range(12)])
        kd = np.array([P['kd_st'] if st[S.LEGS[j // 3]] else P['kd_sw'] for j in range(12)])
        a = min(1.0, DT / max(P['g_tau'], 1e-3))
        self.kpl += a * (kp - self.kpl); self.kdl += a * (kd - self.kdl)
        tgtv = (q1 - self.tgt) / DT
        self.tgt = q1; self.ff = ff
        return dict(tgt=q1, tgtv=tgtv, kp=self.kpl.copy(), kd=self.kdl.copy(), ff=ff, on=True)

    def _to_stance(self, l, f, Rk):
        if self.P['ka'] > 0:
            f[:] = Rk.T @ (S.H[l] + f) - S.H[l]
        self.mode[l] = 'st'; self.land[l] = (f[2], 0.0)

    def _vel_at(self, l, p):
        q = S.H[l] + p
        return np.array([self.cmd[0] - self.cmd[2] * q[1], self.cmd[1] + self.cmd[2] * q[0]])

    def _ground_z(self, l):
        return -self.P['h']

    def _swing(self, l, f, s, Rk):
        P = self.P; duty, T = P['duty'], P['T']
        g = self.goal[l].copy()
        Tst = duty * T
        d = self._vel_at(l, g) * Tst / 2
        if P['k_v']:
            off = P['k_v'] * (self.vp[:2] - self.cmd[:2])
            n = float(np.linalg.norm(off))
            d += off * min(1.0, 0.12 / max(n, 1e-9))
        g[:2] += d
        w = -(1 - duty) * T
        v0 = self._vel_at(l, np.append(self.up0[l], 0)); v1 = self._vel_at(l, g)
        if P['sx'] and P['sx'] < 1:
            sx = P['sx']; ge = g[:2] + v1 * (1 - sx) * (1 - duty) * T
            if s <= sx:
                u = s / sx; u3, u4, u5, w2 = u ** 3, u ** 4, u ** 5, w * sx
                f[:2] = ((1 - 10 * u3 + 15 * u4 - 6 * u5) * self.up0[l] + (u - 6 * u3 + 8 * u4 - 3 * u5) * w2 * v0
                         + (-4 * u3 + 7 * u4 - 3 * u5) * w2 * v1 + (10 * u3 - 15 * u4 + 6 * u5) * ge)
            else:
                f[:2] = ge - v1 * (s - sx) * (1 - duty) * T
        else:
            s3, s4, s5 = s ** 3, s ** 4, s ** 5
            f[:2] = ((1 - 10 * s3 + 15 * s4 - 6 * s5) * self.up0[l] + (s - 6 * s3 + 8 * s4 - 3 * s5) * w * v0
                     + (-4 * s3 + 7 * s4 - 3 * s5) * w * v1 + (10 * s3 - 15 * s4 + 6 * s5) * g[:2])
        lift = P['lift'] * self.lift_k
        if P['soft_v'] > 0:
            k = (P['lift'], (1 - duty) * T, P['soft_v'], P['soft_z'])
            if self._sl is None or self._sl.key != k:
                self._sl = G.SoftLift(*k)
            z = self.lift_k * self._sl(s)
        else:
            z = lift * 64 * s ** 3 * (1 - s) ** 3
        z0 = self.upz[l] * (1 - s) ** 2 * (1 + 2 * s) if self.upz[l] else 0.0
        f[2] = self._ground_z(l) + z + z0

    def _joints(self, Rk):
        out = []
        st = self.stance()
        for l in S.LEGS:
            f = self.feet[l]
            if not st[l] and self.P['ka'] > 0:
                f = Rk.T @ (S.H[l] + f) - S.H[l]
            for k in range(13):
                try:
                    out += list(S.ik(l, f, check=False)[:3]); break
                except S.Unreachable:
                    f = np.array([f[0] * 0.95, f[1], f[2] * 0.97]) if k < 11 else self.ref[l]
        return np.array(out)

    def _vmc(self, q):
        P = self.P
        st = self.stance()
        for l in S.LEGS:
            self.gw[l] = float(np.clip(self.gw[l] + (DT / 0.05 if st[l] else -DT / 0.05), 0.0, 1.0))
        Fz = P['gff'] * self.W + P['vmc_kz'] * (P['h'] - self.h_est) - P['vmc_dz'] * self.v[2]
        Mx = self.vs * (-P['vmc_kr'] * self.r - P['vmc_dr'] * self.gyro[0])
        My = self.vs * (-P['vmc_kp'] * self.pitch - P['vmc_dp'] * self.gyro[1])
        if Fz <= 0 and not Mx and not My:
            return np.zeros(12)
        Rv = self.Rb if P['ff_meas'] else np.eye(3)
        c = Rv @ self.c
        pts = np.array([Rv @ (S.H[l] + S.fk(l, q[3 * i], q[3 * i + 1], float(S.tout_of(q[3 * i + 2])))) - c for i, l in enumerate(S.LEGS)])
        wv = np.array([max(self.gw[l], 1e-6) for l in S.LEGS])
        A = np.vstack([np.ones(4), pts[:, 1], -pts[:, 0]])
        b = np.array([Fz, Mx, My])
        Wd = np.diag(wv)
        f = Wd @ A.T @ np.linalg.solve(A @ Wd @ A.T + 1e-4 * np.eye(3), b)
        f = np.clip(f, 0.0, 2 * self.W) * np.minimum(1.0, wv / 1e-3)
        out = np.zeros(12)
        for i, l in enumerate(S.LEGS):
            if f[i] <= 0:
                continue
            out[3 * i:3 * i + 3] = M.torque_map(l, q[3 * i:3 * i + 3], Rv) @ np.array([0.0, 0.0, f[i]]) / S.N
        return out
