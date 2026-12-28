import math

import numpy as np

import comcal as CC
import mpc as M
import simlib as S

LEGS = S.LEGS
DT = CC.DT
mj = CC.mj
D2R = math.pi / 180

DEFAULT = dict(CC.DEFAULT, motion='twist', stop_T=0.3, home_T=0.8, foot_T=0.5, w_T=0.25)
MOTIONS = dict(
    twist='体をひねる', circle='体を回す', bow='おじぎと伸び', wiggle='お尻を振る', paw='お手', dance='ダンス',
)
IB = dict(x=0, y=1, z=2, roll=3, pitch=4, yaw=5)
NX = 22


def neutral():
    x = np.zeros(NX)
    x[18:] = 1.0
    return x


class Seq:
    def __init__(self):
        self.x = neutral()
        self.segs = []

    def _set(self, x, kw):
        x = x.copy()
        for k, v in kw.items():
            if k in IB:
                x[IB[k]] = v * (D2R if k in ('roll', 'pitch', 'yaw') else 1.0)
            elif k == 'foot':
                for l, p in v.items():
                    i = LEGS.index(l); x[6 + 3 * i:9 + 3 * i] = p
            elif k == 'w':
                for l, p in v.items():
                    x[18 + LEGS.index(l)] = p
        return x

    def to(self, T, name, **kw):
        a, b = self.x.copy(), self._set(self.x, kw)
        self.segs.append((T, lambda s, a=a, b=b: a + (b - a) * mj(s), name))
        self.x = b
        return self

    def hold(self, T, name):
        a = self.x.copy()
        self.segs.append((T, lambda s, a=a: a, name))
        return self

    def osc(self, T, n, name, ramp=None, **kw):
        a = self.x.copy()
        r = ramp if ramp is not None else min(0.25, 1.0 / n)
        comp = []
        for k, v in kw.items():
            if k in IB:
                comp.append((IB[k], v[0] * (D2R if k in ('roll', 'pitch', 'yaw') else 1.0), v[1] * D2R))
            elif k == 'foot':
                for l, (amp, ph) in v.items():
                    i = LEGS.index(l)
                    for j in range(3):
                        if amp[j]:
                            comp.append((6 + 3 * i + j, amp[j], ph * D2R))

        def f(s, a=a, comp=comp, r=r, n=n):
            env = mj(min(s / r, 1.0)) * mj(min((1 - s) / r, 1.0))
            x = a.copy()
            for i, amp, ph in comp:
                x[i] += env * amp * math.sin(2 * math.pi * n * s + ph)
            return x
        self.segs.append((T, f, name))
        return self


def build(motion, pv=0.20):
    q = Seq()
    if motion == 'twist':
        q.osc(3.2, 2, '左右に傾ける', roll=(12, 0))
        q.osc(3.2, 2, '前後に傾ける', pitch=(9, 0))
        q.osc(3.2, 2, '向きを振る', yaw=(14, 0))
        q.osc(4.8, 3, '傾きを回す', roll=(9, 0), pitch=(7, 90))
    elif motion == 'circle':
        q.osc(4.0, 2, '円を描く', x=(0.045, 90), y=(0.045, 0))
        q.to(0.8, '下げる', z=-0.050)
        q.osc(3.0, 3, '屈伸', z=(0.040, 0))
        q.osc(4.0, 2, '低い所で円を描く', x=(0.045, 90), y=(0.045, 0), z=(0.030, 0))
        q.to(0.8, '戻る', z=0.0)
    elif motion == 'bow':
        q.to(1.0, 'おじぎ', pitch=16, z=-0.035, x=0.020)
        q.hold(0.6, 'おじぎ')
        q.osc(1.2, 2, 'おじぎで小さく揺れる', pitch=(3, 0))
        q.to(1.0, '戻る', pitch=0, z=0, x=0)
        q.to(1.0, '伸び', pitch=-13, z=-0.030, x=-0.030)
        q.hold(0.8, '伸び')
        q.to(1.0, '戻る', pitch=0, z=0, x=0)
    elif motion == 'wiggle':
        q.to(0.6, '前を下げる', pitch=8, z=-0.015)
        q.osc(4.0, 5, 'お尻を振る', yaw=(10, 0), y=(-pv * math.sin(10 * D2R), 0))
        q.hold(0.3, '止まる')
        q.osc(2.5, 5, 'お尻を速く振る', yaw=(4, 0), y=(-pv * math.sin(4 * D2R), 0))
        q.to(0.6, '戻る', pitch=0, z=0)
    elif motion == 'paw':
        q.to(1.0, '重心を寄せる', x=-0.040, y=0.060, roll=-3)
        q.to(0.3, '右前の荷重を抜く', w={'FR': 0.0})
        q.to(0.7, '右前を上げる', foot={'FR': (0.140, -0.010, 0.150)})
        q.osc(2.4, 4, 'お手', foot={'FR': ((0.0, 0.0, 0.035), 0)})
        q.hold(0.3, 'お手')
        q.to(0.7, '右前を下ろす', foot={'FR': (0.0, 0.0, 0.0)})
        q.to(0.3, '荷重を戻す', w={'FR': 1.0})
        q.to(1.0, '戻る', x=0, y=0, roll=0)
    elif motion == 'dance':
        b = 0.5
        q.to(b, '構える', z=-0.030)
        q.osc(8 * b, 8, '弾む', ramp=0.125, z=(0.020, 0))
        q.osc(8 * b, 4, '左右に揺れる', ramp=0.125, y=(0.045, 0), roll=(8, 0), z=(0.015, 90))
        q.osc(8 * b, 4, '前後に揺れる', ramp=0.125, x=(0.035, 0), pitch=(7, 0), z=(0.015, 90))
        q.osc(8 * b, 2, '円を描く', ramp=0.125, x=(0.045, 90), y=(0.045, 0), yaw=(8, 0))
        q.to(b, '前を下げる', pitch=8)
        q.osc(8 * b, 4, 'お尻を振る', ramp=0.125, yaw=(9, 0), y=(-pv * math.sin(9 * D2R), 0))
        q.to(b, '戻る', pitch=0)
        q.osc(4 * b, 4, '弾む', ramp=0.25, z=(0.020, 0))
        q.to(2 * b, 'おじぎ', pitch=15, z=-0.035, x=0.020)
        q.hold(2 * b, 'おじぎ')
        q.to(2 * b, '戻る', pitch=0, z=0, x=0)
        return q.segs
    else:
        raise KeyError(motion)
    return q.segs


def pose_at(segs, tau):
    for T, f, name in segs:
        if tau <= T:
            return f(max(tau, 0.0) / T), name
        tau -= T
    T, f, name = segs[-1]
    return f(1.0), name


class Show(CC.ComCal):
    def __init__(self, props, P=None):
        self.x = neutral()
        self.P0 = dict(DEFAULT, **(P or {}))
        self.segs = build(self.P0['motion'])
        self.total = sum(T for T, _, _ in self.segs)
        self.tau = 0.0
        super().__init__(props, self.P0)
        self.stage = MOTIONS[self.P['motion']]
        self.feet = None
        self.d0, self.anch = np.zeros((4, 3)), False

    def tick(self, s, want=None):
        if not self.anch:
            self.anch = True
            if self.feet is not None:
                for i, l in enumerate(LEGS):
                    self.d0[i] = np.asarray(self.feet[l], float) - np.array([self.o[0], S.SIDE[l] * S.D_OFF + self.o[1], -self.h])
        return super().tick(s, want)

    def _feet(self):
        x = self.x
        d, R = x[0:3], S.rpy(x[3], x[4], x[5])
        out = {}
        for i, l in enumerate(LEGS):
            pw = S.H[l] + np.array([self.o[0], S.SIDE[l] * S.D_OFF + self.o[1], -self.h]) + self.d0[i] + x[6 + 3 * i:9 + 3 * i]
            out[l] = R.T @ (pw - d) - S.H[l]
        return out

    def _out(self):
        P, x = self.P, self.x
        for i, l in enumerate(LEGS):
            self.lz[l] = max(float(x[8 + 3 * i]), 0.0); self.w[l] = float(x[18 + i])
        f = self._feet(); q = np.zeros(12)
        for i, l in enumerate(LEGS):
            q[3 * i:3 * i + 3] = S.ik(l, f[l], check=False)[:3]
        v = np.zeros(12) if self.prev is None else (q - self.prev) / DT
        self.prev = q
        import brain as BR
        ub = S.rpy(x[3], x[4], x[5]).T @ np.array([0.0, 0.0, 1.0])
        hc = self.h - float(x[2]) + self.pr['c'][2]
        c = self.o - hc * ub[:2] / max(ub[2], 0.5)
        fz = BR.share(q, self.w, self.W, c)
        ff = np.zeros(12)
        for i, l in enumerate(LEGS):
            ff[3 * i:3 * i + 3] = M.torque_map(l, q[3 * i:3 * i + 3], np.eye(3)) @ (fz[i] * ub) / S.N
        ff *= P['gff']
        ks = P['kp'] if P.get('kp_sw') is None else P['kp_sw']; ds = P['kd'] if P.get('kd_sw') is None else P['kd_sw']
        air = [self.lz[l] > 1e-6 for l in LEGS]
        kp = np.array([ks if air[j // 3] else P['kp'] for j in range(12)], float); kd = np.array([ds if air[j // 3] else P['kd'] for j in range(12)], float)
        a = min(1.0, DT / max(P['g_tau'], 1e-3))
        self.kpl += a * (kp - self.kpl); self.kdl += a * (kd - self.kdl)
        return dict(tgt=q, tgtv=v, kp=self.kpl.copy(), kd=self.kdl.copy(), ff=ff, on=True)

    def _script(self):
        P = self.P; u = 0.0
        while self.tau < self.total:
            rate = 1.0
            if self.halt:
                u = min(1.0, u + DT / P['stop_T']); rate = 1.0 - mj(u)
                if u >= 1.0:
                    break
            self.tau = min(self.tau + rate * DT, self.total)
            if self.tau >= self.total and P.get('loop') and not self.halt:
                self.tau = 0.0
            self.x, self.note = pose_at(self.segs, self.tau)
            yield
        if self.halt and self.tau < self.total:
            yield from self._home()
        self.x = neutral()

    def _home(self):
        P = self.P
        steps = []
        x1 = self.x.copy(); x1[6:18] = 0.0
        if np.abs(self.x[6:18]).max() > 1e-6:
            steps.append((P['foot_T'], x1, '足を下ろす'))
        x2 = x1.copy(); x2[18:] = 1.0
        if np.abs(self.x[18:] - 1.0).max() > 1e-6:
            steps.append((P['w_T'], x2, '荷重を戻す'))
        steps.append((P['home_T'], neutral(), '立ち位置へ戻る'))
        for T, xb, name in steps:
            xa = self.x.copy(); n = max(int(round(T / DT)), 1); self.note = name
            for k in range(1, n + 1):
                self.x = xa + (xb - xa) * mj(k / n); yield

    def row(self):
        r = super().row()
        r[0], r[14] = 6.0, self.tau
        return r

    def label(self):
        return '%s・%s（%.0f / %.0f 秒）' % (MOTIONS[self.P['motion']], self.note, self.tau, self.total)

    def summary(self):
        return {}
