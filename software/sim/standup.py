import numpy as np

import simlib as S

STAND_H = 0.400


class Plan:
    def __init__(self, pos, rpy, feet):
        self.seg = []
        self.cur = dict(pos=np.array(pos, float), rpy=np.array(rpy, float), feet={l: np.array(f, float) for l, f in feet.items()})
        self.T = 0.0

    def go(self, dur, pos=None, rpy=None, feet=None, lift=None, name=''):
        a = self.cur
        b = dict(pos=np.array(pos, float) if pos is not None else a['pos'].copy(),
                 rpy=np.radians(rpy) if rpy is not None else a['rpy'].copy(),
                 feet={l: (np.array(feet[l], float) if feet and l in feet else a['feet'][l].copy()) for l in S.LEGS})
        self.seg.append((self.T, dur, a, b, lift or {}, name))
        self.cur = b
        self.T += dur
        return self

    def at(self, t):
        for t0, dur, a, b, lift, name in self.seg:
            if t <= t0 + dur or (t0, dur) == (self.seg[-1][0], self.seg[-1][1]):
                u = np.clip((t - t0) / dur, 0, 1)
                s = S.minjerk(u)
                feet = {}
                for l in S.LEGS:
                    if l in lift:
                        w = S.minjerk((u - 0.15) / 0.7)
                        f = a['feet'][l] * (1 - w) + b['feet'][l] * w
                        f = f + np.array([0, 0, lift[l] * 64 * u ** 3 * (1 - u) ** 3])
                    else:
                        f = a['feet'][l] * (1 - s) + b['feet'][l] * s
                    feet[l] = f
                return a['pos'] * (1 - s) + b['pos'] * s, a['rpy'] * (1 - s) + b['rpy'] * s, feet
        raise ValueError

    def joints(self, t):
        p, r, f = self.at(t)
        return S.body_ik(p, S.rpy(*r), f)

    def name(self, t):
        return [s[5] for s in self.seg if t >= s[0]][-1]

    def lifting(self, t):
        return any(bool(s[4]) and s[0] <= t < s[0] + s[1] for s in self.seg)


def feet_from_q(q):
    f = {l: S.H[l] + S.fk(l, q[i * 3], q[i * 3 + 1], float(S.tout_of(q[i * 3 + 2]))) for i, l in enumerate(S.LEGS)}
    return f, S.R_FOOT - float(np.mean([f[l][2] for l in S.LEGS]))


STEP_T, STEP_LIFT = 0.15, 0.025


def trot_in(xy, z, t3=3.0, dx=0.039, h=STAND_H, ts=STEP_T, gap=0.05, lift=STEP_LIFT, step=True):
    f = {l: np.array([xy[l][0], xy[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    zz = h + S.R_FOOT
    p.go(t3, pos=[dx, 0, zz], name='まっすぐ上げる')
    if not step:
        return keep_end(p)
    for pair, nm in ((('FR', 'BL'), '右前と左後ろを合わせる'), (('FL', 'BR'), '左前と右後ろを合わせる')):
        p.go(ts, feet={l: np.array([S.H[l][0] + dx, S.SIDE[l] * (0.075 + S.D_OFF), S.R_FOOT]) for l in pair}, lift={l: lift for l in pair}, name=nm)
        p.go(gap, name=nm)
    return p.go(0.15, name='基準姿勢へ')


LOWER_V, LOWER_KNEE = 0.12, 154.0


def lower_from_q(q):
    f, z = feet_from_q(q)
    feet = {l: np.array([f[l][0], f[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z], [0, 0, 0], feet)
    low = z
    for zz in np.arange(z, 0.06, -0.004):
        try:
            if max(S.ik(l, feet[l] - np.array([0, 0, zz]) - S.H[l])[3] for l in S.LEGS) > LOWER_KNEE:
                break
        except S.Unreachable:
            break
        low = zz
    return p.go(max(0.5, (z - low) / LOWER_V), pos=[0, 0, low], name='伏せる')


def back_in(xy, z, back=0.05, slide=0.07, z_slide=0.22, off=0.02, t_place=0.8, place_lift=0.012, t3=3.0, h=STAND_H, ts=STEP_T, gap=0.05, lift=STEP_LIFT, step=True):
    f = {l: np.array([xy[l][0], xy[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    tgt = {l: np.array([S.H[l][0] - back, xy[l][1], S.R_FOOT]) for l in S.LEGS}
    for g in (('FR', 'BL'), ('FL', 'BR')):
        p.go(t_place, feet={l: tgt[l] for l in g}, lift={l: place_lift for l in g}, name='足先を後ろへ置く')
    zz = h + S.R_FOOT
    x_end = -back + off
    t1 = t3 * (z_slide - z) / (zz - z) * 1.6
    p.go(t1, pos=[slide, 0, z_slide], name='上げながら前へ寄せる')
    p.go(t3 - t1 * 0.6, pos=[x_end, 0, zz], name='まっすぐ上げる')
    if not step:
        return keep_end(p)
    for pair, nm in ((('FR', 'BL'), '右前と左後ろを合わせる'), (('FL', 'BR'), '左前と右後ろを合わせる')):
        p.go(ts, feet={l: np.array([S.H[l][0] + x_end, S.SIDE[l] * (0.075 + S.D_OFF), S.R_FOOT]) for l in pair}, lift={l: lift for l in pair}, name=nm)
        p.go(gap, name=nm)
    return p.go(0.15, name='基準姿勢へ')


def keep_end(p):
    p.go(0.15, name='立った（足はその場のまま）')
    p.keep = True
    return p


RISE = dict(now=trot_in, keep=back_in, back=back_in)
RISE_JA = dict(now='V1', keep='V2', back='V3')


def rise_from_q(q, kind='now', dt=None):
    f, z = feet_from_q(q)
    xy = {l: f[l][:2] for l in S.LEGS}
    step = kind != 'keep'
    tries = [('back %d' % (b * 1000), lambda b=b: back_in(xy, z, back=b, slide=0.07 * b / 0.05, step=step)) for b in (0.05, 0.04, 0.03, 0.02)] if kind in ('back', 'keep') else []
    tries.append(('now', lambda: trot_in(xy, z, step=step)))
    err = None
    for name, make in tries:
        try:
            p = make()
            for t in np.linspace(0, p.T, 60):
                p.joints(t)
            if dt:
                t = 0.0
                while t < p.T:
                    t = min(t + dt, p.T)
                    p.joints(t)
            p.kind = name
            return p
        except S.Unreachable as x:
            err = err or x
    raise err


def trot_in_from_q(q):
    f, z = feet_from_q(q)
    p = trot_in({l: f[l][:2] for l in S.LEGS}, z)
    for t in np.linspace(0, p.T, 25):
        p.joints(t)
    return p
