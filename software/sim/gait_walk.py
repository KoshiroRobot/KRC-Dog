import json
import math
import os

import numpy as np

import balance as B
import mpc as M
import simlib as S

DT = 0.005
LEGS = S.LEGS
PHASE = dict(BL=0.0, FL=0.75, BR=0.5, FR=0.25)
ORDER = ['BL', 'FL', 'BR', 'FR']
W_SPEED = math.radians(384.0)
RAMP = np.array([0.5, 0.5, 1.0])
GFF_STEP = 0.06
HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, 'gait_walk_params.json')

DEFAULT = dict(
    T=1.0, duty=0.8, lift=0.06, h=0.40, dx=-0.015, sy=0.0,
    kp=30.0, kd=0.15, kp_sw=1.0,
    gff=0.5,
    sway=0.0, zmp_d=0.03,
    k_fp=0.0, fp_max=0.12,
    vm_kr=0.0, vm_dr=0.0,
    att_sw=0.0, att_st=0.0,
    td=0, td_thr=40.0, td_s=0.6, td_srch=0.03, td_v=0.25, td_relax=0.10,
    wait=0, wait_frac=0.5, wait_max=0.15,
    push_T=1.0,
    sx=1.0,
    lift_n=2.0,
)


def load(name):
    d = json.load(open(PARAMS, encoding='utf-8'))
    return dict(DEFAULT, **d[name]['p'])


def vel_at(cmd, l, p):
    q = S.H[l] + p
    return np.array([cmd[0] - cmd[2] * q[1], cmd[1] + cmd[2] * q[0]])


def share3(P, w, Wt, c, tx=0.0, ty=0.0):
    wv = np.maximum(w, 1e-6)
    A = np.vstack([np.ones(4), P[:, 1] - c[1], -(P[:, 0] - c[0])])
    b = np.array([Wt, tx, ty])
    Wd = np.diag(wv)
    f = Wd @ A.T @ np.linalg.solve(A @ Wd @ A.T + 1e-6 * np.eye(3), b)
    return np.clip(f, 0.0, 3 * Wt) * np.minimum(1.0, wv / 1e-3)


class ZmpPlan:
    N = 200

    def __init__(self, ref, duty, T, h, d, k):
        self.k = k
        if k <= 0:
            self.c = np.zeros((self.N, 2)); return
        pts = {l: (S.H[l] + ref[l])[:2] for l in LEGS}
        ctr = np.mean([pts[l] for l in LEGS], 0)
        z = np.zeros((self.N, 2))
        for i in range(self.N):
            ph = i / self.N
            sw = [l for l in LEGS if (ph + PHASE[l]) % 1 >= duty]
            if not sw:
                z[i] = np.nan; continue
            tri = np.array([pts[l] for l in LEGS if l not in sw])
            z[i] = self._inside(tri, ctr, d)
        idx = np.arange(self.N); ok = ~np.isnan(z[:, 0])
        for j in range(2):
            z[:, j] = np.interp(idx, np.r_[idx[ok] - self.N, idx[ok], idx[ok] + self.N], np.r_[z[ok, j], z[ok, j], z[ok, j]])
        z -= ctr
        w = 2 * np.pi * np.fft.rfftfreq(self.N, d=T / self.N)
        Z = np.fft.rfft(z, axis=0)
        self.c = k * np.fft.irfft(Z / (1 + (h / 9.81) * w[:, None] ** 2), n=self.N, axis=0)
        self.zmp = k * z

    @staticmethod
    def _inside(tri, p, d):
        cen = tri.mean(0)
        best, q = None, p.copy()
        for _ in range(3):
            for i in range(3):
                a, b = tri[i], tri[(i + 1) % 3]
                t = b - a; n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
                n = n if n @ (cen - a) > 0 else -n
                m = n @ (q - a) - d
                if m < 0:
                    q = q - m * n
        return q

    def at(self, ph):
        if self.k <= 0:
            return np.zeros(2)
        x = ph * self.N; i = int(x) % self.N; u = x - int(x)
        return self.c[i] * (1 - u) + self.c[(i + 1) % self.N] * u


class Walk:

    def __init__(self, p=None, props=None):
        self.p = dict(DEFAULT, **(p or {}))
        self.props = props or M.load_props()
        P = self.p
        self.W = self.props['m'] * 9.81
        self.ref = {l: np.array([P['dx'], S.SIDE[l] * S.D_OFF + P['sy'], -P['h']]) for l in LEGS}
        self.feet = {l: self.ref[l].copy() for l in LEGS}
        self.mode = {l: 'st' for l in LEGS}
        self.up0 = {l: self.ref[l][:2].copy() for l in LEGS}
        self.goal = {l: self.ref[l].copy() for l in LEGS}
        self.zt = {l: -P['h'] for l in LEGS}
        self.gw = np.ones(4)
        self.est = B.Estimator()
        self.zmp = ZmpPlan(self.ref, P['duty'], P['T'], P['h'] + S.R_FOOT, P['zmp_d'], P['sway'])
        self.ph, self.on, self.t = 0.0, False, 0.0
        self.lift_k = 0.0
        self.cmd, self.ramp = np.zeros(3), np.zeros(3)
        self.wait_t, self.last = 0.0, None
        self.fz = np.zeros(4)
        self.tgt = None
        self.push_w = 0.0
        self.n_wait = self.n_early = self.n_late = self.n_rate = 0
        self.c_now = np.zeros(2)
        self.just = {l: False for l in LEGS}
        self.kp_tau, self.kpl = 0.0, None
        self.halt, self.frozen, self.vs = False, False, 1.0

    def calibrate(self, sens):
        self.est.att.calibrate(np.asarray(sens['gyro'], float), np.asarray(sens['acc'], float))

    def start(self):
        self.on = True

    def stance(self):
        return {l: self.mode[l] == 'st' for l in LEGS}

    def stop(self):
        self.halt = True

    def stopped(self):
        return self.frozen and all(self.mode[l] == 'st' and abs(self.zt[l] + self.p['h']) < 1e-4 for l in LEGS)

    def tilt_deg(self):
        return math.degrees(max(abs(self.est.r), abs(self.est.pitch)))

    def row(self):
        return np.r_[2.0, self.ph, [('st', 'sw', 'sr').index(self.mode[l]) for l in LEGS], self.fz, self.est.v[:2], math.degrees(self.est.r), math.degrees(self.est.pitch), self.n_early, self.n_late]

    def tick(self, sens, want=(0.0, 0.0, 0.0)):
        P, dt = self.p, DT
        q = np.asarray(sens['q'], float)
        self.est.update(sens, dt, self.stance())
        e = self.est
        self.t += dt
        tau = np.asarray(sens['iq'], float) * S.KT * S.N
        for i, l in enumerate(LEGS):
            J = M.jacobian(l, q[3 * i:3 * i + 3])
            try:
                f = -np.linalg.solve(J.T, tau[3 * i:3 * i + 3])
            except np.linalg.LinAlgError:
                f = np.zeros(3)
            self.fz[i] = f[2]
        want = np.asarray(want, float) if self.on and not self.halt else np.zeros(3)
        self.ramp += np.clip(want - self.ramp, -RAMP * dt, RAMP * dt)
        self.cmd += (self.ramp - self.cmd) * dt / 0.12
        cmd = self.cmd
        self.push_w = float(np.clip((np.linalg.norm(e.v - cmd[:2]) - B.PUSHED[0]) / (B.PUSHED[1] - B.PUSHED[0]), 0, 1))
        T = P['T'] * (1 - (1 - P['push_T']) * self.push_w)
        duty = P['duty']
        if self.on and not self.frozen:
            self.lift_k = min(1.0, self.lift_k + dt / (T * P['lift_n']))
            self._clock(dt, T, duty)
        vfb = e.v_slow + self.push_w * (e.v - e.v_slow)
        for i, l in enumerate(LEGS):
            f = self.feet[l]
            if self.mode[l] == 'st':
                f[:2] -= vel_at(cmd, l, f) * dt
                self.zt[l] += (-P['h'] - self.zt[l]) * min(1.0, dt / max(P['td_relax'], dt))
                f[2] = self.zt[l]
            elif self.mode[l] == 'sw':
                s = ((self.ph + PHASE[l]) % 1 - duty) / (1 - duty)
                if self.just[l]:
                    s = 0.0
                g = self.goal[l].copy()
                g[:2] += vel_at(cmd, l, g) * duty * T / 2
                off = P['k_fp'] * (vfb - cmd[:2])
                n = float(np.linalg.norm(off))
                if n > P['fp_max']:
                    off *= P['fp_max'] / n
                g[:2] += off
                w = -(1 - duty) * T
                v0, v1 = vel_at(cmd, l, np.append(self.up0[l], 0)), vel_at(cmd, l, g)
                sx = P['sx']
                if sx < 0.999:
                    ge = g[:2] + v1 * (1 - sx) * (1 - duty) * T
                    if s <= sx:
                        u = s / sx; u3, u4, u5 = u ** 3, u ** 4, u ** 5; w2 = w * sx
                        f[:2] = ((1 - 10 * u3 + 15 * u4 - 6 * u5) * self.up0[l] + (u - 6 * u3 + 8 * u4 - 3 * u5) * w2 * v0
                                 + (-4 * u3 + 7 * u4 - 3 * u5) * w2 * v1 + (10 * u3 - 15 * u4 + 6 * u5) * ge)
                    else:
                        f[:2] = ge - v1 * (s - sx) * (1 - duty) * T
                else:
                    s3, s4, s5 = s ** 3, s ** 4, s ** 5
                    f[:2] = ((1 - 10 * s3 + 15 * s4 - 6 * s5) * self.up0[l] + (s - 6 * s3 + 8 * s4 - 3 * s5) * w * v0
                             + (-4 * s3 + 7 * s4 - 3 * s5) * w * v1 + (10 * s3 - 15 * s4 + 6 * s5) * g[:2])
                f[2] = -P['h'] + P['lift'] * self.lift_k * 64 * s ** 3 * (1 - s) ** 3
                if P['td'] and s >= P['td_s'] and self.fz[i] > P['td_thr']:
                    self._land(l, early=True)
            else:
                f[:2] -= vel_at(cmd, l, f) * dt
                f[2] = max(f[2] - P['td_v'] * dt, -P['h'] - P['td_srch'])
                if self.fz[i] > P['td_thr'] or f[2] <= -P['h'] - P['td_srch'] + 1e-9:
                    self._land(l, early=False)
        self.just = {l: False for l in LEGS}
        self.c_now = self.zmp.at(self.ph) * (self.lift_k if self.on else 0.0)
        st = np.array([self.mode[l] == 'st' for l in LEGS])
        nxt = self._next_lift(T, duty)
        for i, l in enumerate(LEGS):
            want_w = 1.0 if st[i] else 0.0
            if st[i] and nxt is not None and nxt[0] == l and nxt[1] < GFF_STEP:
                want_w = max(0.0, nxt[1] / GFF_STEP)
            self.gw[i] = float(np.clip(want_w, self.gw[i] - dt / GFF_STEP, self.gw[i] + dt / GFF_STEP))
        Rs = B.rot_rp(self.vs * P['att_st'] * float(np.clip(e.r, -0.3, 0.3)), self.vs * P['att_st'] * float(np.clip(e.pitch, -0.3, 0.3)))
        Rw = B.rot_rp(self.vs * P['att_sw'] * float(np.clip(e.r, -0.3, 0.3)), self.vs * P['att_sw'] * float(np.clip(e.pitch, -0.3, 0.3)))
        q1 = np.zeros(12)
        for i, l in enumerate(LEGS):
            f = self.feet[l].copy()
            f[:2] -= self.c_now
            R = Rs if self.mode[l] == 'st' else Rw
            f = R.T @ (S.H[l] + f) - S.H[l]
            for k in range(13):
                try:
                    q1[3 * i:3 * i + 3] = S.ik(l, f, check=False)[:3]
                    break
                except S.Unreachable:
                    f = np.array([f[0] * 0.95, f[1], f[2] * 0.97]) if k < 11 else self.ref[l]
        if self.tgt is None:
            self.tgt = q1.copy()
        dq = np.clip(q1 - self.tgt, -math.degrees(W_SPEED) * dt, math.degrees(W_SPEED) * dt)
        if np.any(np.abs(q1 - self.tgt) > math.degrees(W_SPEED) * dt + 1e-9):
            self.n_rate += 1
        q1 = self.tgt + dq
        Pf = np.array([S.H[l][:2] + S.fk(l, q1[3 * i], q1[3 * i + 1], float(S.tout_of(q1[3 * i + 2])))[:2] for i, l in enumerate(LEGS)])
        c = np.array(self.props['c'][:2])
        tx = self.vs * (-P['vm_kr'] * e.r - P['vm_dr'] * e.wr)
        ty = self.vs * (-P['vm_kr'] * e.pitch - P['vm_dr'] * e.wp)
        fz = share3(Pf, self.gw, P['gff'] * self.W, c, tx, ty) if (P['gff'] > 0 or P['vm_kr'] > 0 or P['vm_dr'] > 0) else np.zeros(4)
        ff = np.zeros(12)
        for i, l in enumerate(LEGS):
            if fz[i] != 0:
                ff[3 * i:3 * i + 3] = M.torque_map(l, q1[3 * i:3 * i + 3], np.eye(3)) @ np.array([0.0, 0.0, fz[i]]) / S.N
        kp = np.full(12, P['kp']); kd = np.full(12, P['kd'])
        for i, l in enumerate(LEGS):
            if self.mode[l] != 'st':
                kp[3 * i:3 * i + 3] *= P['kp_sw']
        if self.kp_tau > 0:
            self.kpl = kp.copy() if self.kpl is None else self.kpl + min(1.0, dt / self.kp_tau) * (kp - self.kpl)
            kp = self.kpl.copy()
        tgtv = (q1 - self.tgt) / dt
        self.tgt = q1
        return dict(tgt=q1, tgtv=tgtv, kp=kp, kd=kd, ff=ff, on=True)

    def _next_lift(self, T, duty):
        best = None
        for l in LEGS:
            if self.mode[l] != 'st':
                continue
            a = (duty - (self.ph + PHASE[l]) % 1) % 1
            if best is None or a < best[1]:
                best = (l, a * T)
        return best if self.on else None

    def _clock(self, dt, T, duty):
        P = self.p
        self.just = {l: False for l in LEGS}
        ph1 = self.ph + dt / T
        for l in LEGS:
            a0, a1 = (self.ph + PHASE[l]) % 1, (ph1 + PHASE[l]) % 1
            if self.mode[l] == 'st' and a0 < duty <= a1 + (1.0 if a1 < a0 else 0.0):
                if self.halt and float(np.linalg.norm(self.cmd)) < 0.005:
                    self.frozen = True
                    return
                if P['wait'] and self.last is not None and self.wait_t < P['wait_max']:
                    j = LEGS.index(self.last)
                    others = all(self.mode[k] == 'st' for k in LEGS if k != l)
                    if not others or self.fz[j] < P['wait_frac'] * self.W / 4:
                        self.wait_t += dt; self.n_wait += 1
                        return
                self.wait_t = 0.0
                self.mode[l] = 'sw'
                self.up0[l] = self.feet[l][:2].copy()
                self.goal[l] = self.ref[l].copy()
                self.just[l] = True
        self.ph = ph1 % 1
        for l in LEGS:
            if self.mode[l] == 'sw' and not self.just[l]:
                a = (self.ph + PHASE[l]) % 1
                if a < duty and a < 0.5:
                    if P['td']:
                        self.mode[l] = 'sr'; self.n_late += 1
                    else:
                        self._land(l, early=False, sched=True)

    def _land(self, l, early, sched=False):
        f = self.feet[l]
        if early:
            self.n_early += 1
        self.zt[l] = f[2] if not sched else -self.p['h']
        self.mode[l] = 'st'
        self.last = l
