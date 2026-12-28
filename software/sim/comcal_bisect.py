import math
import numpy as np
import simlib as S
import comcal as CC
from gait import DX_LIM, SY_LIM
LEGS = S.LEGS; DT = CC.DT
PAIRS = CC.PAIRS
NAME = CC.NAME

DEFAULT = dict(
    CC.DEFAULT,
    eps=0.005,
    tthres=0.45,
)


def pitch_of(R):
    return -math.asin(float(np.clip(R[2, 0], -1, 1)))


def cross2(a, b): return float(a[0] * b[1] - a[1] * b[0])


def intersect(p1, p2, q1, q2):
    d1, d2 = p2 - p1, q2 - q1
    s = cross2(q1 - p1, d2) / cross2(d1, d2)
    return p1 + s * d1


class ComCalB(CC.ComCal):

    def __init__(self, props, P=None):
        super().__init__(props, dict(DEFAULT, **(P or {})))
        self.stage = '準備'
        self.pair = None; self.xl = self.xu = self.xm = None; self.pe = None
        self.res = {}
        self.ph = 0

    def label(self): return '重心キャリブレーション（論文の二分探索）・%s・%s' % (self.stage, self.note)

    def summary(self):
        r = lambda v: None if v is None else round(float(v) * 1e3, 1)
        A, B = self.res.get('A', {}), self.res.get('B', {})
        return dict(how='bisect', dx=round(float(self.o[0]) * 1e3, 1), sy=round(float(self.o[1]) * 1e3, 1),
                    xc=r(getattr(self, 'c', (None, None))[0]), yc=r(getattr(self, 'c', (None, None))[1]),
                    n=len(self.trials), ok=bool(getattr(self, 'conv', False)), halt=bool(self.halt),
                    xA=r(A.get('xm')), xB=r(B.get('xm')),
                    lA=r(A.get('xl')), uA=r(A.get('xu')), lB=r(B.get('xl')), uB=r(B.get('xu')))

    def row(self):
        R = self.R; f = lambda v: float('nan') if v is None else float(v) * 1e3
        return [4.0, {'A': 1.0, 'B': 2.0}.get(self.pair, 0.0)] + [0.0 if self.lz[l] < 1e-6 else 1.0 for l in LEGS] + \
               [f(self.xl), f(self.xu), f(self.xm), float('nan') if self.pe is None else math.degrees(self.pe),
                float(self.o[0]) * 1e3, float(self.o[1]) * 1e3,
                math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(pitch_of(R)), float(len(self.trials)), float(self.ph)]

    def _lift_read(self, pair):
        P = self.P; up = PAIRS[pair]
        p0 = pitch_of(self.R)
        n_un = int(round(P['t_un'] / DT))
        self.ph = 1
        for k in range(1, n_un + 1):
            for l in up: self.w[l] = 1 - CC.mj(k / n_un)
            yield
        t = 0.0
        while t <= P['tthres'] + 1e-9:
            t += DT
            z = P['lift'] * CC.mj(min(t / P['t_up'], 1.0))
            for l in up: self.lz[l] = z
            if t >= P['t_up']: self.ph = 2
            yield
        pe = pitch_of(self.R) - p0
        self.ph = 3
        n_dn = int(round(P['t_dn'] / DT))
        for k in range(1, n_dn + 1):
            for l in up: self.lz[l] = P['lift'] * (1 - CC.mj(k / n_dn))
            yield
        for l in up: self.lz[l] = 0.0
        for k in range(1, n_un + 1):
            for l in up: self.w[l] = CC.mj(k / n_un)
            yield
        self.ph = 0
        return pe

    def _find_support_vector(self, pair, o_nom, xu, xl):
        P = self.P
        assert xu > xl
        self.pair = pair
        xm = None
        while xu - xl > P['eps']:
            xm = (xu + xl) / 2
            self.xl, self.xu, self.xm = xl, xu, xm
            o1 = o_nom + np.array([xm, 0.0])
            self.note = '%sで立つ線を前へ %+.1f mm（範囲 %+.1f〜%+.1f mm）' % (NAME['B' if pair == 'A' else 'A'], xm * 1e3, xl * 1e3, xu * 1e3)
            yield from self._move(o1)
            yield from self._settle()
            if self.halt: return None
            self.note += '・%s を上げる' % NAME[pair]
            pe = yield from self._lift_read(pair)
            self.pe = pe
            fwd = pe > 0
            if fwd: xl = xm
            else: xu = xm
            self.trials.append(dict(t=self.t, n=len(self.trials) + 1, pair=pair, xm=xm, pe=math.degrees(pe), xl=xl, xu=xu, o=self.o.tolist()))
            self.log.append(dict(self.trials[-1], kind='bisect'))
            self.note = '%s を上げた・pitch error %+.2f°（%s）→ 範囲 %+.1f〜%+.1f mm' % (NAME[pair], math.degrees(pe), '前へ倒れた' if fwd else '後ろへ倒れた', xl * 1e3, xu * 1e3)
            if self.halt: return None
        self.xl, self.xu = xl, xu
        return dict(xm=xm, xl=xl, xu=xu)

    def _script(self):
        P = self.P
        self.stage = '4 本で立つ'; self.note = '落ち着くのを待つ'
        yield from self._settle()
        if self.halt: return
        o_nom = self.o.copy()
        xl0, xu0 = DX_LIM[0] - o_nom[0], DX_LIM[1] - o_nom[0]
        for pair, step in (('A', '3'), ('B', '4')):
            self.stage = '%sで立つ線を探す（論文の 2 の %s 行）' % (NAME['B' if pair == 'A' else 'A'], step)
            r = yield from self._find_support_vector(pair, o_nom, xu0, xl0)
            if r is None: return
            self.res[pair] = r
        foot = lambda l, x: S.H[l][:2] + o_nom + np.array([x, S.SIDE[l] * S.D_OFF])
        sa = [l for l in LEGS if l not in PAIRS['A']]; sb = [l for l in LEGS if l not in PAIRS['B']]
        c = intersect(foot(sa[0], self.res['A']['xm']), foot(sa[1], self.res['A']['xm']), foot(sb[0], self.res['B']['xm']), foot(sb[1], self.res['B']['xm']))
        self.c = c
        f0 = lambda l: S.H[l][:2] + np.array([0.0, S.SIDE[l] * S.D_OFF])
        c0 = intersect(f0(sa[0]), f0(sa[1]), f0(sb[0]), f0(sb[1]))
        o_res = np.clip(c - c0, [DX_LIM[0], SY_LIM[0]], [DX_LIM[1], SY_LIM[1]])
        self.conv = True
        self.stage = '終わり'; self.note = '交点 前へ %+.1f・左へ %+.1f mm → 足の真ん中をそこへ' % (c[0] * 1e3, c[1] * 1e3)
        self.pair = None
        yield from self._move(o_res)
        yield from self._settle()
        self.result = self.o.copy()
