import math
import numpy as np
import simlib as S, mpc as M, balance as B
from gait import DX_LIM, SY_LIM
LEGS = S.LEGS; DT = 0.005
PAIRS = {'A': ('FR', 'BL'), 'B': ('FL', 'BR')}

DEFAULT = dict(
    h=0.400, dx=-0.0182, sy=0.0,
    kp=30.0, kd=0.20, gff=0.8,
    kp_sw=None, kd_sw=None, g_tau=0.02,
    sq_depth=0.030, sq_T=1.5, sq_n=0, sq_wait=0.3,
    dx_meas=-0.040,
    lift=0.080, t_un=0.10, t_up=0.15, t_hold=0.15, t_dn=0.15,
    tol_m=0.5,
    n_ok=2,
    hold_ok=False,
    gain=0.5, step_max=0.015,
    move_T=0.8, settle_min=0.6, settle_w=2.0, settle_max=3.0,
    yaw_g=0.5, yaw_lead=0.030, yaw_max=6.0, yaw_v=120.0,
    tol_pk=1.5, tol_yaw=2.5,
    roll_T=2.0, roll0=0.0, roll_max=0.010, ref=None, box=0.010,
    w_pend=4.6, t_dead=0.06,
)


def mj(s): return s * s * s * (10 - 15 * s + 6 * s * s)


class ComCal:
    def __init__(self, props, P=None):
        self.pr = props; self.P = dict(DEFAULT, **(P or {})); P = self.P
        self.W = props['m'] * 9.81
        self.o = np.array([P['dx'], P['sy']])
        self.h = P['h']; self.lz = {l: 0.0 for l in LEGS}; self.w = {l: 1.0 for l in LEGS}
        self.att = B.Attitude(); self.R = np.eye(3)
        self.prev = None; self.gb = np.zeros(3)
        self.kpl = np.full(12, float(P['kp'])); self.kdl = np.full(12, float(P['kd']))
        self.stage = '準備'; self.note = ''; self.done = False
        self.log = []
        self.est1 = None; self.trials = []; self.yff = {}
        self.tilt = 0.0; self.dy = 0.0
        self.lo, self.hi = np.array([DX_LIM[0], SY_LIM[0]]), np.array([DX_LIM[1], SY_LIM[1]])
        self.s = None; self.t = 0.0
        self.g = self._script()

    def calibrate(self, s): self.att.calibrate(s['gyro'], s['acc'])
    def start(self): self.att.start()

    def tick(self, s, want=None):
        self.s = s; self.R = self.att.update(s['gyro'], s['acc'], DT); self.t += DT
        if not self.done:
            try: next(self.g)
            except StopIteration: self.done = True; self.stage = '終わり'
        return self._out()

    def stance(self): return {l: self.lz[l] < 1e-4 for l in LEGS}

    halt, vs, started = False, 0.0, True
    yc = 0.0
    cmd = np.zeros(3)
    def stop(self): self.halt = True
    def stopped(self): return self.done
    def tilt_deg(self): return math.degrees(math.acos(float(np.clip(self.R[2, 2], -1, 1))))
    def row(self):
        R = self.R
        return [2.0, 0.0] + [0.0 if self.lz[l] < 1e-4 else 1.0 for l in LEGS] + [0.0] * 6 + [math.degrees(math.atan2(R[2, 1], R[2, 2])), -math.degrees(math.asin(float(np.clip(R[2, 0], -1, 1)))), float(len(self.trials)), math.degrees(self.yc)]
    def label(self): return '重心キャリブレーション・%s・%s' % (self.stage, self.note)
    def summary(self):
        e1 = self.est1; mm = getattr(self, 'mm', {}); pk = getattr(self, 'pk', {})
        r1 = lambda d, k: None if k not in d else round(d[k], 1)
        return dict(dx=round(float(self.o[0]) * 1e3, 1), sy=round(float(self.o[1] - self.dy) * 1e3, 1), roll=round(math.degrees(self.tilt), 2), sy_tilt=round(self.dy * 1e3, 1), dx1=None if e1 is None else round(float(e1[0]) * 1e3, 1), sy1=None if e1 is None else round(float(e1[1]) * 1e3, 1),
                    n=len(self.trials), ok=bool(getattr(self, 'conv', False)), halt=bool(self.halt),
                    mA=r1(mm, 'A'), mB=r1(mm, 'B'), pkA=r1(pk, 'A'), pkB=r1(pk, 'B'), yA=r1(getattr(self, 'yk', {}), 'A'), yB=r1(getattr(self, 'yk', {}), 'B'))

    def _feet(self):
        return {l: np.array([self.o[0], S.SIDE[l] * S.D_OFF + self.o[1], -self.h + self.lz[l]]) for l in LEGS}

    def _out(self):
        P = self.P; f = self._feet(); q = np.zeros(12)
        if self.yc:
            cy, sy = math.cos(self.yc), math.sin(self.yc); Rz = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1.0]])
            f = {l: Rz @ (S.H[l] + f[l]) - S.H[l] for l in LEGS}
        for i, l in enumerate(LEGS): q[3 * i:3 * i + 3] = S.ik(l, f[l], check=False)[:3]
        v = np.zeros(12) if self.prev is None else (q - self.prev) / DT
        self.prev = q
        c = np.r_[self.o, self.pr['c'][2]]
        import brain as BR
        ff = BR.grav_ff(q, self.w, dict(m=self.pr['m'], c=c)) * P['gff']
        ks = P['kp'] if P.get('kp_sw') is None else P['kp_sw']; ds = P['kd'] if P.get('kd_sw') is None else P['kd_sw']
        air = [self.lz[l] > 1e-6 for l in LEGS]
        kp = np.array([ks if air[j // 3] else P['kp'] for j in range(12)], float); kd = np.array([ds if air[j // 3] else P['kd'] for j in range(12)], float)
        a = min(1.0, DT / max(P['g_tau'], 1e-3))
        self.kpl += a * (kp - self.kpl); self.kdl += a * (kd - self.kdl)
        return dict(tgt=q, tgtv=v, kp=self.kpl.copy(), kd=self.kdl.copy(), ff=ff, on=True)

    def _forces(self):
        q, iq = self.s['q'], self.s['iq']; u = self.R[2]
        F = np.zeros(4); pf = np.zeros((4, 3))
        for i, l in enumerate(LEGS):
            J = M.jacobian(l, q[3 * i:3 * i + 3])
            F[i] = (-np.linalg.solve(J.T, iq[3 * i:3 * i + 3] * S.KT[3 * i:3 * i + 3] * S.N)) @ u
            pf[i] = S.H[l] + S.fk(l, q[3 * i], q[3 * i + 1], float(S.tout_of(q[3 * i + 2])))
        return F, pf, u

    def _cop(self, acc):
        Fp, Fs, u, zf = acc
        cop = Fp / Fs; u = u / np.linalg.norm(u); t = (self.pr['c'][2] - zf / Fs) / u[2]
        return cop + t * u[:2]

    def _wait(self, T):
        for _ in range(int(round(T / DT))): yield

    def _settle(self):
        P = self.P; n = 0; ok = 0; buf = []
        while True:
            yield
            n += 1; g = self.s['gyro']; buf.append(g.copy())
            if len(buf) > 60: buf.pop(0)
            w = np.degrees(np.linalg.norm(g - np.mean(buf, 0))) if len(buf) > 20 else 99
            ok = ok + 1 if w < P['settle_w'] else 0
            if (n * DT >= P['settle_min'] and ok * DT >= 0.3) or n * DT >= P['settle_max'] or self.halt: break
        self.gb = np.mean(buf, 0)

    def _level(self):
        P = self.P; n = int(round(P['roll_T'] / DT)); a = np.zeros(3); hc = self.h + self.pr['c'][2]
        ref = self.o.copy() if P['ref'] is None else np.asarray(P['ref'], float)
        for _ in range(n):
            yield
            a += self.s['acc']
        self.tilt = math.atan2(a[1], a[2])
        self.dy = float(np.clip(-hc * (math.tan(self.tilt) - math.tan(P['roll0'])), -P['roll_max'], P['roll_max']))
        c = ref + np.array([0.0, self.dy])
        self.lo = np.maximum(c - P['box'], [DX_LIM[0], SY_LIM[0]]); self.hi = np.minimum(c + P['box'], [DX_LIM[1], SY_LIM[1]])
        self.note = '横の傾き %+.1f° → 足を横へ %+.1f mm' % (math.degrees(self.tilt), self.dy * 1e3)
        yield from self._move(np.clip(self.o + np.array([0.0, self.dy]), self.lo, self.hi))
        yield from self._settle()

    def _move(self, o1, T=None):
        o0 = self.o.copy(); T = T or self.P['move_T']; n = max(int(round(T / DT)), 1)
        for k in range(1, n + 1):
            self.o = o0 + (np.asarray(o1) - o0) * mj(k / n); yield

    def _squat(self):
        P = self.P; h0 = self.h; n = int(round(P['sq_T'] / DT)); res = []
        for sgn in (-1, +1):
            acc = [np.zeros(2), 0.0, np.zeros(3), 0.0]
            for k in range(1, n + 1):
                s_ = k / n; self.h = (h0 if sgn < 0 else h0 - P['sq_depth']) + sgn * P['sq_depth'] * mj(s_)
                yield
                if 0.15 < s_ < 0.85:
                    F, pf, u = self._forces(); F = np.clip(F, 0, None)
                    acc[0] += (F[:, None] * pf[:, :2]).sum(0); acc[1] += F.sum(); acc[2] += u * F.sum(); acc[3] += (F * pf[:, 2]).sum()
            res.append(self._cop(acc))
            yield from self._wait(P['sq_wait'])
        self.h = h0
        return res

    def _lift(self, pair):
        P = self.P; up = PAIRS[pair]; sup = [l for l in LEGS if l not in up]
        f = self._feet(); pa, pb = [S.H[l] + f[l] for l in sup]
        front, rear = (pa, pb) if pa[0] > pb[0] else (pb, pa)
        a = (front - rear)[:2]; a = np.r_[a / np.linalg.norm(a), 0.0]
        nrm = np.cross([0, 0, 1.0], a)[:2]
        n_un = int(round(P['t_un'] / DT))
        for k in range(1, n_un + 1):
            for l in up: self.w[l] = 1 - mj(k / n_un)
            yield
        T = P['t_up'] + P['t_hold'] + P['t_dn']; n = int(round(T / DT)); tha = 0.0; pk = 0.0; s = 0.0; t40 = 0.0
        ff = self.yff.get(pair); psi = 0.0; tr = []
        def yaw(k):
            nonlocal psi
            psi += float(self.s['gyro'][2] - self.gb[2]) * DT; tr.append(psi)
            self.yc = 0.0 if ff is None or k >= len(ff) else float(ff[k])
        self.yc = 0.0 if ff is None else float(ff[0])
        for k in range(1, n + 1):
            t = k * DT
            z = P['lift'] * (mj(min(t / P['t_up'], 1.0)) if t < P['t_up'] + P['t_hold'] else 1 - mj(min((t - P['t_up'] - P['t_hold']) / P['t_dn'], 1.0)))
            for l in up: self.lz[l] = z
            yield
            yaw(k)
            tha += float((self.s['gyro'] - self.gb) @ a) * DT
            s += tha
            if abs(tha) > abs(pk): pk = tha
            if t <= 0.40 + 1e-9: t40 = tha
        for l in up: self.lz[l] = 0.0
        for k in range(1, n_un + 1):
            for l in up: self.w[l] = mj(k / n_un)
            yield
            yaw(n + k)
        self.yc = 0.0
        ypk = max(tr[:n], key=abs)
        if P['yaw_g'] > 0: self.yff[pair] = self._yaw_learn(ff, np.array(tr))
        m = s / n
        u = max(T - P['t_dead'], 0.0); F = math.sinh(P['w_pend'] * u) / (P['w_pend'] * T) - u / T
        hc = self.h + self.pr['c'][2]
        d = -m * hc / F
        return dict(d=d, nrm=nrm, m=math.degrees(m), pk=math.degrees(pk), th40=math.degrees(t40), yaw=math.degrees(ypk))

    def _yaw_learn(self, ff, psi):
        P = self.P; N = len(psi); L = int(round(P['yaw_lead'] / DT))
        y = (np.zeros(N) if ff is None else ff) - P['yaw_g'] * np.r_[psi[L:], np.full(L, psi[-1])]
        w = np.hanning(11)[1:-1]; y = np.convolve(np.pad(y, 4, mode='edge'), w / w.sum(), 'valid')
        e = np.array([mj(min(1.0, k * DT / 0.05)) * mj(min(1.0, (N - 1 - k) * DT / 0.10)) for k in range(N)])
        lim = math.radians(P['yaw_max']); y = np.clip(y * e, -lim, lim)
        dv = np.abs(np.diff(y)).max() / DT
        return y * min(1.0, math.radians(P['yaw_v']) / max(dv, 1e-9))

    def _script(self):
        P = self.P
        self.stage = '段 1：4 本で立って屈伸' if P['sq_n'] > 0 else '基準姿勢'; self.note = '落ち着くのを待つ'
        yield from self._settle()
        if P['sq_n'] > 0:
            self.note = '測る姿勢へ（足を股の真下より %.0f mm 後ろに）' % (-P['dx_meas'] * 1e3)
            yield from self._move(np.array([P['dx_meas'], self.o[1]]))
            yield from self._settle()
            if self.halt: return
            cs = []
            for rep in range(P['sq_n']):
                self.note = '屈伸 %d 回目' % (rep + 1)
                dn, up = yield from self._squat()
                c = (dn + up) / 2; cs.append(c)
                if self.halt: return
                self.log.append(dict(t=self.t, kind='squat', rep=rep, down=dn.tolist(), up=up.tolist(), c=c.tolist(), o=self.o.tolist()))
            c = np.clip(np.mean(cs, 0), [DX_LIM[0], SY_LIM[0]], [DX_LIM[1], SY_LIM[1]]); self.est1 = c
            self.note = '重心の真下へ胴体を寄せる（足を前後 %+.0f・左右 %+.0f mm に）' % (c[0] * 1e3, c[1] * 1e3)
            yield from self._move(c)
            yield from self._settle()
        yield from self._level()
        if self.halt: return
        self.stage = '段 2：対角の 2 本で立つ' if P['sq_n'] > 0 else '対角の 2 本で立つ'
        hist = {'A': [], 'B': []}
        self.mm = {}; self.pk = {}; self.yk = {}; self.yff = {}; self.conv = False; run = 0; self.run = 0
        self.gp = {'A': float(P['gain']), 'B': float(P['gain'])}
        n = -1
        while True:
            n += 1
            pair = 'AB'[n % 2]; name = '右前と左後' if pair == 'A' else '左前と右後'
            self.note = '%d 回目：%s を上げる' % (n + 1, name)
            if self.halt: return
            r = yield from self._lift(pair)
            h = hist[pair]
            if h and r['m'] * h[-1]['m'] < 0: self.gp[pair] *= 0.5
            gp = self.gp[pair]
            run = run + 1 if abs(r['m']) <= P['tol_m'] and abs(r['pk']) <= P['tol_pk'] and abs(r['yaw']) <= P['tol_yaw'] else 0
            step = (0.0 if (P['hold_ok'] and run) else gp) * r['d'] * r['nrm']; nn = np.linalg.norm(step)
            if nn > P['step_max']: step *= P['step_max'] / nn
            o1 = np.clip(self.o + step, self.lo, self.hi); step = o1 - self.o
            edge = '・幅の端' if (o1 <= self.lo + 1e-6).any() or (o1 >= self.hi - 1e-6).any() else ''
            h.append(r); self.mm[pair] = r['m']; self.pk[pair] = r['pk']; self.yk[pair] = r['yaw']; self.run = run
            self.trials.append(dict(t=self.t, n=n + 1, pair=pair, d=r['d'], m=r['m'], pk=r['pk'], th40=r['th40'], yaw=r['yaw'], gain=gp, run=run, o=self.o.tolist(), step=step.tolist()))
            self.log.append(dict(self.trials[-1], kind='lift'))
            if run >= 2 * P['n_ok']:
                self.conv = True; self.note = '両方の対角で %d 回ずつ（続けて %d 回）、倒れの平均 %.1f°・山 %.1f°・ねじれ %.1f° 以下 → 終わり' % (P['n_ok'], 2 * P['n_ok'], P['tol_m'], P['tol_pk'], P['tol_yaw']); yield from self._wait(0.8); break
            self.note = '%d 回目：%s を上げた・倒れ 平均 %+.1f・山 %+.1f°・ねじれ %+.1f°（合格が続けて %d / %d 回）→ 胴体を寄せる（足を前後 %+.0f・左右 %+.0f mm・寄せる割合 %.3g%s）' % (n + 1, name, r['m'], r['pk'], r['yaw'], run, 2 * P['n_ok'], step[0] * 1e3, step[1] * 1e3, gp, edge)
            yield from self._settle()
            if self.halt: return
            yield from self._move(o1)
            yield from self._settle()
        self.result = self.o.copy()


NAME = {'A': '右前と左後', 'B': '左前と右後'}


class DiagHold(ComCal):
    def __init__(self, props, P=None):
        self.ph, self.pair, self.nxt, self.req, self.npress = 'stand', None, 'A', True, 1
        super().__init__(props, P)
        self.stage = '対角で立つ'

    def can_flip(self): return not self.halt and not self.req and self.ph in ('stand', 'up')

    def flip(self):
        if not self.can_flip():
            return False
        self.req, self.npress = True, self.npress + 1
        return True

    def _up(self, pair):
        P = self.P; up = PAIRS[pair]; self.pair, self.ph = pair, 'lifting'
        n = int(round(P['t_un'] / DT))
        for k in range(1, n + 1):
            for l in up: self.w[l] = 1 - mj(k / n)
            yield
        n = int(round(P['t_up'] / DT))
        for k in range(1, n + 1):
            for l in up: self.lz[l] = P['lift'] * mj(k / n)
            yield
        self.ph = 'up'

    def _down(self):
        P = self.P; up = PAIRS[self.pair]; self.ph = 'lowering'
        n = int(round(P['t_dn'] / DT))
        for k in range(1, n + 1):
            for l in up: self.lz[l] = P['lift'] * (1 - mj(k / n))
            yield
        for l in up: self.lz[l] = 0.0
        n = int(round(P['t_un'] / DT))
        for k in range(1, n + 1):
            for l in up: self.w[l] = mj(k / n)
            yield
        self.ph, self.pair = 'stand', None

    def _script(self):
        while True:
            if self.halt:
                if self.ph == 'up':
                    yield from self._down()
                return
            if self.req:
                self.req = False
                if self.ph == 'stand':
                    p = self.nxt
                    yield from self._up(p)
                    self.nxt = 'B' if p == 'A' else 'A'
                else:
                    yield from self._down()
                continue
            yield

    def label(self):
        if self.halt:
            return '対角で立つ：止めています（上げていた足を下ろして 4 本で立ちます）'
        if self.ph == 'stand':
            return '対角で立つ：4 本で立っています。押すと%sを上げます（「止める」で抜ける）' % NAME[self.nxt]
        if self.ph == 'up':
            return '対角で立つ：%sを上げています（%sで立っている）。押すと下ろして 4 本で立ちます' % (NAME[self.pair], NAME['B' if self.pair == 'A' else 'A'])
        return '対角で立つ：%sを%sています' % (NAME[self.pair], '上げ' if self.ph == 'lifting' else '下ろし')

    def row(self):
        R = self.R
        try:
            F, _pf, _u = self._forces()
        except Exception:
            F = np.full(4, np.nan)
        up = PAIRS[self.pair] if self.pair else ()
        return [3.0, {'A': 1.0, 'B': 2.0}.get(self.pair, 0.0)] + [1.0 if self.lz[l] > 1e-6 else 0.0 for l in LEGS] + [float(x) for x in F] + \
               [max([self.lz[l] for l in up], default=0.0) * 1e3, min([self.w[l] for l in up], default=1.0),
                math.degrees(math.atan2(R[2, 1], R[2, 2])), -math.degrees(math.asin(float(np.clip(R[2, 0], -1, 1)))), float(self.npress),
                float(('stand', 'lifting', 'up', 'lowering').index(self.ph))]
