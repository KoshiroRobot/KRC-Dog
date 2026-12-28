import math

import numpy as np

import gait_fb as GF
import simlib as S

DT = GF.DT
GUARD = dict(
    cp_on=0.10,
    first='dir',
    cp_back=0.02,
    home_tol=0.010, home_max=4,
    settle_T=0.6,
    floor_on=0.4, floor_T=0.3,
)
STEP = dict(T=0.45, k_v=0.2, lift=0.06)


def inside(P, x):
    P = np.asarray(P, float)
    c = P.mean(0)
    P = P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]
    d = 1e9
    for i in range(len(P)):
        a, e = P[i], P[(i + 1) % len(P)] - P[i]
        d = min(d, float((-e[1] * (x[0] - a[0]) + e[0] * (x[1] - a[1])) / max(float(np.hypot(*e)), 1e-9)))
    return d


class Guard(GF.FbTrot):
    def __init__(self, props, P=None, G=None):
        self.G = dict(GUARD, **(G or {}))
        super().__init__(props, P)

    def reset(self):
        super().reset()
        self.frozen = True
        self.lift_k = 1.0
        self.run_t, self.rest_t = 0.0, 99.0
        self.kv0 = self.P['k_v']; self.home_n = 0
        self.nstep = 0
        self.fzs, self.air_t = None, 0.0
        self.cp = 0.2
        self.pq = None

    def _st_phase(self, l):
        return 0.5 if self.frozen else super()._st_phase(l)

    def moving(self):
        return not self.frozen

    def margin(self):
        if self.pq is None:
            return 0.2
        Rb = self.Rb
        feet = np.array([(Rb @ (S.H[l] + self.pq[l]))[:2] for l in S.LEGS])
        xi = (Rb @ self.c)[:2] + self.vp[:2] * math.sqrt(max(self.h_est, 0.1) / 9.81)
        return inside(feet, xi)

    def pick(self):
        Rb = self.Rb
        feet = np.array([(Rb @ (S.H[l] + self.pq[l]))[:2] for l in S.LEGS])
        d = (Rb @ self.c)[:2] + self.vp[:2] * math.sqrt(max(self.h_est, 0.1) / 9.81) - feet.mean(0)
        return GF.PAIR[S.LEGS[int(np.argmax((feet - feet.mean(0)) @ d))]]

    def _level(self):
        return float(np.linalg.norm(self.vp[:2])), self.cp * 1000

    def tick(self, sens, want=(0, 0, 0)):
        g, P = self.G, self.P
        self.cp = self.margin()
        fz = float(np.clip(self.fz, 0.0, None).sum())
        self.fzs = fz if self.fzs is None else self.fzs + (DT / 0.1) * (fz - self.fzs)
        floor = self.fzs > g['floor_on'] * self.W
        self.air_t = 0.0 if floor else self.air_t + DT
        if self.frozen:
            self.rest_t += DT
            line = g['cp_on'] if self.rest_t >= g['settle_T'] else 0.0
            if not self.halt and self.started and floor and self.pq is not None and self.cp < line:
                self.frozen, self.run_t = False, 0.0
                first = self.pick() if g['first'] == 'dir' else g['first']
                if first is not None and ((P['duty'] - 0.5 * first) - self.ph) % 1 > 0.25:
                    self.ph = (self.ph + 0.5) % 1
                self.nstep += 1
        elif not self.halt:
            self.run_t += DT
            calm = self.cp >= g['cp_on'] + g['cp_back']
            if self.cp < g['cp_on']:
                self.home_n = 0
            ph0, ph1 = self.ph, self.ph + DT / P['T']
            for off in (0.0, 0.5):
                b = (P['duty'] - off) % 1
                if (ph0 - b) % 1 > (ph1 - b) % 1:
                    away = max(float(np.linalg.norm(self.feet[l][:2] - self.ref[l][:2])) for l in S.LEGS)
                    if self.air_t >= g['floor_T'] or (calm and (away <= g['home_tol'] or self.home_n >= g['home_max'])):
                        self.frozen, self.rest_t, self.home_n = True, 0.0, 0
                    elif calm:
                        self.home_n += 1
                    else:
                        self.home_n = 0
            self.P['k_v'] = 0.0 if self.home_n > 0 else self.kv0
        return super().tick(sens, (0, 0, 0))

    def row(self):
        r = super().row()
        r[0], r[14], r[15] = 5.0, self.nstep, 0.0 if self.frozen else 1.0
        return r

    def label(self):
        return '立つ（押されても耐える）：%s・踏み出し %d 回' % ('立っています' if self.frozen else '足を出して耐えています', self.nstep)
