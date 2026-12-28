import json
import math
import os

import numpy as np

import comcal as CC
import gait_fb as GF
import gait_show as SH
import mpc as M
import simlib as S

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, 'dance_plan.json')
DT = CC.DT
mj = CC.mj
D2R = math.pi / 180
ANG = ('roll', 'pitch', 'yaw')
JOINTS = ('body', 'hip', 'knee')
LEAD_MAX = 10.0
PRE, MAIN, POST = '前の余白', '本体', '後ろの余白'
TITLE = 'いろんな動き'
IM, IQ = SH.NX, SH.NX + 4
NX = SH.NX + 16
STEP_MIN, STEP_T, STEP_GAP, STEP_LIFT = 0.006, 0.20, 0.05, 0.030


def neutral():
    x = np.zeros(NX)
    x[18:22] = 1.0
    return x


def _num(v):
    v = round(float(v), 4)
    return int(v) if v == int(v) else v


def load(path=PLAN):
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    song = dict(d['song'])
    bs = float(song['beat_s'])
    cuts, beat = [], 0
    for i, c in enumerate(d['cuts']):
        c = dict(c)
        if c['n'] != i + 1 or c['kind'] not in ('show', 'trot') or float(c['beats']) <= 0:
            raise ValueError('dance_plan.json：カット %s の番号・種類・長さがおかしい' % c.get('n'))
        c['beats'] = _num(c['beats'])
        c['beat0'], c['t0'] = _num(beat), round(beat * bs, 4)
        beat = _num(beat + c['beats'])
        c['t1'] = round(beat * bs, 4)
        c['button'] = 'dance_%02d' % c['n']
        cuts.append(c)
    if abs(beat - float(song['beats'])) > 1e-6:
        raise ValueError('dance_plan.json：カットの長さの合計 %s が全体 %s と合わない' % (beat, song['beats']))
    for c in cuts:
        if c['kind'] == 'show':
            segs_of(c, bs)
        else:
            script_of(c, bs)
    return song, cuts


def scaled(cut, k):
    import copy
    c = copy.deepcopy(cut)
    sp = c.get('spec') or {}
    if c.get('kind') != 'show' or sp.get('type') != 'seq' or k == 1.0:
        return c
    steps = lambda *ks: [st for key in ks for st in sp.get(key, [])]
    lift = any(q in st.get('to', {}) for st in steps('pre', 'main', 'post') for q in ('leg', 'mix', 'foot', 'w'))
    base = {}
    for st in steps('pre'):
        base.update(st.get('to', {}))
    for st in steps('pre', 'main', 'post'):
        for o in st.get('orbit', []):
            o['a'] = round(float(o['a']) * k, 4)
    for st in (steps('main') if lift else steps('pre', 'main', 'post')):
        to = st.get('to', {})
        for q in list(to):
            if q in SH.IB:
                b = float(base.get(q, 0.0)) if lift else 0.0
                to[q] = round(b + k * (float(to[q]) - b), 4)
            elif q == 'leg' and lift:
                for l, p in to[q].items():
                    b = base.get('leg', {}).get(l, p)
                    to[q][l] = [round(float(b[i]) + k * (float(p[i]) - float(b[i])), 2) for i in range(3)]
    return c


def _apply(x, kw):
    x = x.copy()
    for k, v in (kw or {}).items():
        if k in SH.IB:
            x[SH.IB[k]] = float(v) * (D2R if k in ANG else 1.0)
        elif k == 'foot':
            for l, p in v.items():
                i = S.LEGS.index(l)
                x[6 + 3 * i:9 + 3 * i] = p
        elif k == 'w':
            for l, p in v.items():
                x[18 + S.LEGS.index(l)] = float(p)
        elif k == 'leg':
            for l, p in v.items():
                i = S.LEGS.index(l)
                x[IQ + 3 * i:IQ + 3 + 3 * i] = p
        elif k == 'mix':
            for l, p in v.items():
                x[IM + S.LEGS.index(l)] = float(p)
        else:
            raise ValueError('知らない成分 %s' % k)
    return x


def _index(k):
    if k in SH.IB:
        return SH.IB[k], (D2R if k in ANG else 1.0)
    l, ax = k.split('.')
    i = S.LEGS.index(l)
    if ax in JOINTS:
        return IQ + 3 * i + JOINTS.index(ax), 1.0
    return 6 + 3 * i + 'xyz'.index(ax), 1.0


def _terms(osc, beat_s):
    out = []
    for o in osc or []:
        i, u = _index(o['k'])
        out.append((i, float(o['amp']) * u, 2 * math.pi / (float(o['per']) * beat_s), float(o.get('ph', 0.0)) * D2R, o.get('at', 'start')))
    return out


def _segs_osc(sp, beats, beat_s):
    Tm, Tp, Tq = beats * beat_s, float(sp.get('pre_s', 1.0)), float(sp.get('post_s', 1.0))
    if Tp < 0.3 or Tq < 0.3:
        raise ValueError('前後の余白が短すぎる')
    n0 = neutral()
    base = _apply(n0, sp.get('base')) - n0
    terms = _terms(sp.get('osc'), beat_s)

    def pose(t, e):
        x = n0 + e * base
        for i, a, w, ph, _ in terms:
            x[i] += e * a * math.sin(w * t + ph)
        return x
    return [(Tp, lambda s: pose((s - 1) * Tp, mj(s)), PRE), (Tm, lambda s: pose(s * Tm, 1.0), MAIN), (Tq, lambda s: pose(Tm + s * Tq, 1 - mj(s)), POST)]


def _phase(s, r):
    s = min(max(s, 0.0), 1.0)
    if r <= 0:
        return s
    if s > 0.5:
        return 1.0 - _phase(1.0 - s, r)
    if s >= r:
        return (s - r / 2) / (1 - r)
    u = s / r
    return r * (u ** 3 - u ** 4 / 2) / (1 - r)


def _spline(ts, ys):
    ts, ys = np.asarray(ts, float), np.asarray(ys, float)
    n = len(ts)
    h = np.diff(ts)
    if n < 2 or (h <= 0).any():
        raise ValueError('keys の秒が順に並んでいない')
    A, B = np.zeros((n, n)), np.zeros((n, ys.shape[1]))
    A[0, 0] = A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = 1 / h[i - 1], 2 * (1 / h[i - 1] + 1 / h[i]), 1 / h[i]
        B[i] = 3 * ((ys[i] - ys[i - 1]) / h[i - 1] ** 2 + (ys[i + 1] - ys[i]) / h[i] ** 2)
    v = np.linalg.solve(A, B)

    def f(t):
        i = int(min(max(np.searchsorted(ts, t, side='right') - 1, 0), n - 2))
        u = min(max((t - ts[i]) / h[i], 0.0), 1.0)
        return ys[i] * (1 + 2 * u) * (1 - u) ** 2 + ys[i + 1] * u * u * (3 - 2 * u) + h[i] * (v[i] * u * (1 - u) ** 2 - v[i + 1] * u * u * (1 - u))
    return f


def _step(x, st, beat_s):
    T = float(st['s']) if 's' in st else float(st['b']) * beat_s
    if T <= 0:
        raise ValueError('段の長さが 0')
    a = x.copy()
    if 'orbit' in st:
        n, r = float(st.get('turns', 1)), float(st.get('ramp', 0.25))
        c, comp = a.copy(), []
        for o in st['orbit']:
            i, u = _index(o['k'])
            amp, ph = float(o['a']) * u, float(o['ph']) * D2R
            c[i] -= amp * math.sin(ph)
            comp.append((i, amp, ph, int(o.get('n', 1))))

        def f(s, c=c, comp=comp, n=n, r=r):
            p, g = c.copy(), 2 * math.pi * n * _phase(s, r)
            for i, amp, ph, h in comp:
                p[i] += amp * math.sin(h * g + ph)
            return p
        return T, f, f(1.0)
    if 'keys' in st:
        ts, ys, p = [0.0], [a], a
        for t, kw in st['keys']:
            p = _apply(p, kw)
            ts.append(float(t))
            ys.append(p)
        if abs(ts[-1] - T) > 1e-6:
            raise ValueError('keys の最後の秒が段の長さと合わない')
        g = _spline(ts, ys)
        return T, (lambda s, g=g, T=T: g(s * T)), ys[-1].copy()
    b = _apply(a, st.get('to'))
    terms = _terms(st.get('osc'), beat_s)
    ri, ro = float(st.get('ramp_in', 0.25)), float(st.get('ramp_out', 0.25))

    def f(s, a=a, b=b, terms=terms, ri=ri, ro=ro, T=T):
        p = a + (b - a) * mj(s)
        if terms:
            env = (mj(min(s / ri, 1.0)) if ri > 0 else 1.0) * (mj(min((1 - s) / ro, 1.0)) if ro > 0 else 1.0)
            for i, amp, w, ph, at in terms:
                p[i] += env * amp * math.sin(w * ((s - 1) * T if at == 'end' else s * T) + ph)
        return p
    return T, f, b


def _steps(x0, steps, beat_s, name):
    segs, x, tot = [], x0.copy(), 0.0
    for st in steps or []:
        T, f, x = _step(x, st, beat_s)
        segs.append((T, f, name))
        tot += T
    return segs, x, tot


def _segs_seq(sp, beats, beat_s):
    n0 = neutral()
    pre, x, _ = _steps(n0, sp.get('pre'), beat_s, PRE)
    main, x, Tm = _steps(x, sp['main'], beat_s, MAIN)
    post, x, _ = _steps(x, sp.get('post'), beat_s, POST)
    if abs(Tm - beats * beat_s) > 1e-6:
        raise ValueError('main の長さ %.3f 秒がカットの長さ %.3f 秒と合わない' % (Tm, beats * beat_s))
    if np.abs(x[:IQ] - n0[:IQ]).max() > 1e-9:
        raise ValueError('post の終わりが立ち位置になっていない')
    return pre + main + post


def segs_of(cut, beat_s):
    sp = cut['spec']
    if sp.get('type') == 'osc':
        return _segs_osc(sp, cut['beats'], beat_s)
    if sp.get('type') == 'seq':
        return _segs_seq(sp, cut['beats'], beat_s)
    raise ValueError('知らない spec.type %s' % sp.get('type'))


def spans(cut, beat_s, T_trot=None):
    if cut['kind'] == 'trot':
        return int(cut['spec'].get('pre_steps', 4)) * float(T_trot) / 2, cut['beats'] * beat_s, None
    T = {PRE: 0.0, MAIN: 0.0, POST: 0.0}
    for t, _, nm in segs_of(cut, beat_s):
        T[nm] += t
    return T[PRE], T[MAIN], T[POST]


def ik_in(l, p):
    px, py, pz = p[0], -S.SIDE[l] * p[1], p[2]
    zp = -math.sqrt(max(py * py + pz * pz - S.D_OFF ** 2, 1e-6))
    b = math.degrees(math.atan2(pz, py) - math.atan2(zp, -S.D_OFF))
    c = (px * px + zp * zp - S.L1 ** 2 - S.L7 ** 2) / (2 * S.L1 * S.L7)
    t = math.acos(min(max(c, math.cos(math.radians(S.LIM['tout'][1] - 1))), math.cos(math.radians(S.LIM['tout'][0] + 1))))
    q = math.degrees(math.atan2(px, -zp) - math.atan2(S.L7 * math.sin(t), S.L1 + S.L7 * math.cos(t)))
    w = lambda a: (a + 180) % 360 - 180
    lim = lambda v, k: min(max(v, S.LIM[k][0] + 1), S.LIM[k][1] - 1)
    return np.array([lim(w(b), 'body'), lim(w(q), 'hip'), math.degrees(t)])


def shank_R(l, R, j):
    b, a = -S.SIDE[l] * j[0] * D2R, -(j[1] + j[2]) * D2R
    cb, sb, ca, sa = math.cos(b), math.sin(b), math.cos(a), math.sin(a)
    return R @ np.array([[ca, 0.0, sa], [sb * sa, cb, -sb * ca], [-cb * sa, sb, cb * ca]])


def roll_of(R1, R0):
    M_ = R1 @ R0.T
    a = math.acos(min(max((M_[0, 0] + M_[1, 1] + M_[2, 2] - 1) / 2, -1.0), 1.0))
    k = 0.5 if a < 1e-6 else a / (2 * math.sin(a))
    return np.array([k * (M_[0, 2] - M_[2, 0]), -k * (M_[2, 1] - M_[1, 2]), 0.0]) * S.R_FOOT


def joints_of(x, o, h, d0=None):
    d, R = x[0:3], S.rpy(x[3], x[4], x[5])
    J = np.zeros((4, 3))
    for i, l in enumerate(S.LEGS):
        m = min(max(float(x[IM + i]), 0.0), 1.0)
        if m < 1.0:
            pw = S.H[l] + np.array([o[0], S.SIDE[l] * S.D_OFF + o[1], -h]) + x[6 + 3 * i:9 + 3 * i]
            if d0 is not None:
                pw = pw + d0[i]
            J[i] = (1 - m) * ik_in(l, R.T @ (pw - d) - S.H[l])
        if m > 0.0:
            J[i] += m * x[IQ + 3 * i:IQ + 3 + 3 * i]
    return J


class CutShow(SH.Show):
    def __init__(self, props, P=None):
        self.x = neutral()
        self.P0 = dict(SH.DEFAULT, **(P or {}))
        self.cut = c = self.P0['cut']
        self.segs = segs_of(c, float(self.P0['beat_s']))
        self.total = sum(T for T, _, _ in self.segs)
        self.tau = 0.0
        CC.ComCal.__init__(self, props, self.P0)
        self.stage = '%s %d：%s' % (TITLE, c['n'], c['name'])
        self.feet = None
        self.d0, self.anch = np.zeros((4, 3)), False
        self.up_ref = np.array([0.0, 0.0, 1.0])
        self.roll, self.shp = np.zeros((4, 3)), None

    def tick(self, s, want=None):
        if not self.anch:
            self.anch = True
            if self.feet is not None:
                for i, l in enumerate(S.LEGS):
                    self.d0[i] = np.asarray(self.feet[l], float) - np.array([self.o[0], S.SIDE[l] * S.D_OFF + self.o[1], -self.h])
        return CC.ComCal.tick(self, s, want)

    def tilt_off_deg(self):
        return math.degrees(math.acos(float(np.clip(self.R[2] @ self.up_ref, -1, 1))))

    def _out(self):
        P, x = self.P, self.x
        for i, l in enumerate(S.LEGS):
            self.lz[l] = max(float(x[8 + 3 * i]), 0.0)
            self.w[l] = float(x[18 + i])
        J = joints_of(x, self.o, self.h, self.d0 + self.roll)
        Rb = S.rpy(x[3], x[4], x[5])
        sh = [shank_R(l, Rb, J[i]) for i, l in enumerate(S.LEGS)]
        for i, l in enumerate(S.LEGS):
            if self.shp is not None and x[8 + 3 * i] <= 1e-6 and x[IM + i] <= 0:
                self.roll[i] += roll_of(sh[i], self.shp[i])
        self.shp = sh
        q = np.array([[j[0], j[1], float(S.tin_of(j[2]))] for j in J]).ravel()
        v = np.zeros(12) if self.prev is None else (q - self.prev) / DT
        self.prev = q
        import brain as BR
        ub = Rb.T @ np.array([0.0, 0.0, 1.0])
        self.up_ref = ub
        hc = self.h + float(x[2]) + self.pr['c'][2]
        c = self.o - hc * ub[:2] / max(ub[2], 0.5)
        fz = BR.share(q, self.w, self.W, c)
        ff = np.zeros(12)
        for i, l in enumerate(S.LEGS):
            ff[3 * i:3 * i + 3] = M.torque_map(l, q[3 * i:3 * i + 3], np.eye(3)) @ (fz[i] * ub) / S.N
        ff *= P['gff']
        ks = P['kp'] if P.get('kp_sw') is None else P['kp_sw']
        ds = P['kd'] if P.get('kd_sw') is None else P['kd_sw']
        air = [self.lz[l] > 1e-6 for l in S.LEGS]
        kp = np.array([ks if air[j // 3] else P['kp'] for j in range(12)], float)
        kd = np.array([ds if air[j // 3] else P['kd'] for j in range(12)], float)
        a = min(1.0, DT / max(P['g_tau'], 1e-3))
        self.kpl += a * (kp - self.kpl)
        self.kdl += a * (kd - self.kdl)
        return dict(tgt=q, tgtv=v, kp=self.kpl.copy(), kd=self.kdl.copy(), ff=ff, on=True)

    def _restep(self):
        if np.abs(self.d0).max() < STEP_MIN:
            return
        self.note = '足を置き直す'
        for pair in (('FR', 'BL'), ('FL', 'BR')):
            ix = [S.LEGS.index(l) for l in pair]
            a = self.d0.copy()
            n = max(int(round(STEP_T / DT)), 1)
            for k in range(1, n + 1):
                s = k / n
                m = mj(min(max((s - 0.15) / 0.7, 0.0), 1.0))
                e = mj(min(s / 0.25, 1.0)) * mj(min((1 - s) / 0.25, 1.0))
                self.x = neutral()
                for i in ix:
                    self.d0[i] = a[i] * (1 - m)
                    self.x[8 + 3 * i] = STEP_LIFT * 64 * s ** 3 * (1 - s) ** 3
                    self.x[18 + i] = 1.0 - e
                yield
            self.x = neutral()
            for _ in range(int(round(STEP_GAP / DT))):
                yield

    def _script(self):
        P = self.P
        u = 0.0
        t_pre, t_main, _ = spans(self.cut, float(self.P0['beat_s']))
        yield from self._restep()
        while self.tau < self.total:
            rate = 1.0
            if self.halt:
                u = min(1.0, u + DT / P['stop_T'])
                rate = 1.0 - mj(u)
                if u >= 1.0:
                    break
            self.tau = min(self.tau + rate * DT, self.total)
            if P.get('loop') and not self.halt and t_main > 0 and self.tau >= t_pre + t_main:
                self.tau = t_pre + (self.tau - t_pre - t_main)
            self.x, self.note = SH.pose_at(self.segs, self.tau)
            yield
        if self.halt and self.tau < self.total:
            yield from self._home()
        self.x = neutral()

    def _home(self):
        P = self.P
        steps, x0 = [], self.x.copy()
        if x0[IM:IM + 4].max() > 1e-6:
            x0 = x0.copy()
            x0[IM:IM + 4] = 0.0
            steps.append((0.9, x0, '上げた脚を戻す'))
        x1 = x0.copy()
        x1[6:18] = 0.0
        if np.abs(x0[6:18]).max() > 1e-6:
            steps.append((P['foot_T'], x1, '足を下ろす'))
        x2 = x1.copy()
        x2[18:22] = 1.0
        if np.abs(x1[18:22] - 1.0).max() > 1e-6:
            steps.append((P['w_T'], x2, '荷重を戻す'))
        far = max(np.abs(x2[0:3]).max() / 0.12, np.abs(x2[3:6]).max() / (20 * D2R))
        xe = neutral()
        xe[IQ:] = x2[IQ:]
        steps.append((float(np.clip(0.8 * far, P['home_T'], 1.6)), xe, '立ち位置へ戻る'))
        for T, xb, name in steps:
            xa = self.x.copy()
            n = max(int(round(T / DT)), 1)
            self.note = name
            for k in range(1, n + 1):
                self.x = xa + (xb - xa) * mj(k / n)
                yield

    def label(self):
        return '%s（%s・%.0f / %.0f 秒）' % (self.stage, self.note or PRE, self.tau, self.total)


def script_of(cut, beat_s, cap=None):
    sp, Tm = cut['spec'], cut['beats'] * beat_s
    rows = sp['vs'] if 'vs' in sp else [[Tm, sp.get('v', [0.0, 0.0, 0.0])]]
    out, t = [], 0.0
    for s, v in rows:
        v = np.array(v, float)
        if v.shape != (3,) or not np.isfinite(v).all() or float(s) <= 0:
            raise ValueError('トロットの指令がおかしい')
        if cap:
            v = np.array([float(np.clip(v[0], -cap['back'], cap['fwd'])), float(np.clip(v[1], -cap['side'], cap['side'])), float(np.clip(v[2], -cap['turn'], cap['turn']))])
        t += float(s)
        out.append((t, v))
    if abs(t - Tm) > 1e-6:
        raise ValueError('トロットの指令の秒の合計 %.3f がカットの長さ %.3f と合わない' % (t, Tm))
    return out


class CutTrot(GF.FbTrot):
    def __init__(self, props, P=None):
        P = dict(P or {})
        self.cut = c = P.pop('cut')
        self.beat_s = float(P.pop('beat_s'))
        cap = P.pop('hwv', None)
        super().__init__(props, P)
        sp = c['spec']
        self.t_pre = int(sp.get('pre_steps', 4)) * self.P['T'] / 2
        self.t_cmd = max(0.0, self.t_pre - float(sp.get('cmd_lead_s', 1.2)))
        self.t_main = c['beats'] * self.beat_s
        self.v_cut = script_of(c, self.beat_s, cap)
        self.tc, self.auto = 0.0, False
        self.name = '%s %d：%s' % (TITLE, c['n'], c['name'])

    def tick(self, sens, want=(0, 0, 0)):
        t = self.tc
        self.tc += DT
        w = np.zeros(3)
        if self.t_cmd <= t < self.t_pre + self.t_main:
            w = next((v for te, v in self.v_cut if t - self.t_pre < te), self.v_cut[-1][1])
        if t >= self.t_pre + self.t_main and not self.halt:
            self.auto = True
            self.stop()
        return super().tick(sens, w)

    def part(self):
        return PRE if self.tc < self.t_pre else MAIN if self.tc < self.t_pre + self.t_main and not self.halt else POST

    def label(self):
        p = self.part()
        return '%s（%s%s）' % (self.name, p, '・%.0f / %.0f 秒' % (self.tc - self.t_pre, self.t_main) if p == MAIN else '')


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    song, cuts = load()
    V = json.load(open(os.path.join(HERE, 'gait_fb_params.json'), encoding='utf-8'))['P']
    print('%s・%.1f 秒・カット %d' % (song.get('title', song.get('file', '')), song['beats'] * song['beat_s'], len(cuts)))
    for c in cuts:
        a, m, z = spans(c, float(song['beat_s']), V['T'])
        print('%2d %-6s %-4s %6.2f〜%6.2f 秒　前 %.2f・本体 %.2f・後ろ %s 秒　%s' % (c['n'], c['name'], c['kind'], c['t0'], c['t1'], a, m, '成り行き' if z is None else '%.2f' % z, c.get('motion', '')))
