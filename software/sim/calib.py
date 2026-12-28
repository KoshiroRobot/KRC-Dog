import numpy as np

import simlib as S

LEG_JA = ['右前', '左前', '左後ろ', '右後ろ']
JOINT_JA = ['ボディ', '股', '膝']
STOP = np.array([S.LIM['body'][0], S.LIM['hip'][0], float(S.tin_of(S.LIM['tout'][1]))])
PUSH = np.array([-1.0, -1.0, 1.0])
ORDER = (2, 0, 1)
STEP_JA = {2: '膝を畳む側のストッパーへ', 0: 'ボディを外のストッパーへ', 1: '股を後ろのストッパーへ'}
LIE = np.array([0.0, -66.573, STOP[2] - 0.5])
V_FAST = np.array([45.0, 50.0, 60.0])
V_SLOW = np.array([8.0, 8.0, 8.0])
ACC = 400.0
TRAVEL = np.array([105.0, 150.0, 125.0])
BACK = np.array([4.0, 5.0, 3.0])
REL = np.array([0.0, 1.5, 1.0])
OVER = 4.0
FAILS = 3
THR_FAST, THR_SLOW = 1.0, 0.6
EMA_FAST, EMA_SLOW = 0.08, 0.4
SKIP = (3.0, 1.0)
THR_NEAR = 2.5
SLOW_TOL = 1.5
HIT_N = 2
V_MOVE = 40.0
T_ON, T_HOLD, T_CUT, T_CUT_DOWN = 0.5, 0.3, 0.5, 1.5
I_SOFT, I_WIN = 6.5, 0.15
LAG_HIT, LAG_STOP = 2.0, 8.0
RUN = ('on', 'probe', 'pose')
WAIT_JA = {'lift': '持ち上げてから、もう一度押してください', 'down': '起動時姿勢にしました。床に下ろしてから、もう一度押してください'}


class Move:
    def __init__(self, a, b, T):
        self.a, self.b, self.T, self.t = float(a), float(b), max(float(T), 0.05), 0.0

    def step(self, dt):
        self.t = min(self.t + dt, self.T)
        u = self.t / self.T
        return (self.a + (self.b - self.a) * u ** 3 * (10 - 15 * u + 6 * u * u),
                (self.b - self.a) * 30 * u * u * (1 - u) ** 2 / self.T, self.t >= self.T)


class Calib:
    def __init__(self, q, kp, kd):
        self.q0 = np.asarray(q, float).copy()
        self.tgt, self.tgtv = self.q0.copy(), np.zeros(12)
        self.kp0, self.kd0, self.gain = float(kp), float(kd), 1.0
        self.found = np.full(12, np.nan)
        self.peak = np.zeros(12)
        self.corr, self.why = None, ''
        self.phase, self.t, self.g = 'lift', 0.0, -1
        self.ax, self.mv, self.win = [], [], []
        self.on, self.done, self.here, self.t_cut = False, False, False, T_CUT

    def name(self):
        if self.phase in WAIT_JA:
            return WAIT_JA[self.phase]
        return {'on': '通電しています', 'probe': STEP_JA.get(ORDER[self.g] if 0 <= self.g < len(ORDER) else -1, ''), 'pose': '起動時姿勢にしています',
                'hold': 'その場で止めています', 'back': '始めの姿勢へ戻しています', 'cut': '力を抜いています'}.get(self.phase, '')

    def go(self):
        if self.phase == 'lift':
            self.q0 = self.tgt.copy()
            self.phase, self.t, self.on = 'on', 0.0, True
        elif self.phase == 'down':
            self.phase, self.t, self.t_cut = 'cut', 0.0, T_CUT_DOWN
        else:
            return False
        return True

    def stop(self, why):
        if self.phase == 'lift':
            self.why, self.done = why, True
        elif self.phase in RUN:
            self.corr, self.why = None, why
            self.phase, self.t, self.here = 'hold', 0.0, True
        else:
            return False
        return True

    def tick(self, q, iq, dt):
        q, iq = np.asarray(q, float), np.asarray(iq, float)
        self.t += dt
        self.tgtv[:] = 0
        if self.phase == 'lift':
            self.tgt = q.copy()
            return self.out()
        self.peak = np.maximum(self.peak, np.abs(iq))
        if self.phase in RUN:
            self.guard(q, iq, dt)
        if self.phase == 'on':
            u = self.t / T_ON
            if u < 0.5:
                self.tgt = q.copy()
                self.q0 = q.copy()
            self.gain = float(np.clip(2 * u - 1, 0.0, 1.0))
            if self.t >= T_ON:
                self.gain = 1.0
                self.next_group(iq)
        elif self.phase == 'probe':
            j = ORDER[self.g]
            for leg, a in enumerate(self.ax):
                if self.phase == 'probe':
                    self.probe(a, leg * 3 + j, j, q[leg * 3 + j], iq[leg * 3 + j], dt)
            if self.phase == 'probe' and all(a['st'] == 'done' for a in self.ax):
                self.next_group(iq)
        if self.phase == 'hold':
            if self.here:
                self.tgt, self.here = q.copy(), False
            if self.t >= T_HOLD:
                self.move_to(self.q0, 'back')
        elif self.phase in ('back', 'pose'):
            end = True
            for i, m in enumerate(self.mv):
                self.tgt[i], self.tgtv[i], e = m.step(dt)
                end &= e
            if end:
                self.phase, self.t = ('cut' if self.phase == 'back' else 'down'), 0.0
        elif self.phase == 'cut':
            self.gain = max(0.0, 1 - self.t / self.t_cut)
            if self.t >= self.t_cut:
                self.on, self.done = False, True
        return self.out()

    def out(self):
        return (self.tgt.copy(), self.tgtv.copy(), np.full(12, self.kp0 * self.gain), np.full(12, self.kd0), self.on, self.done)

    def guard(self, q, iq, dt):
        lag = np.abs(self.tgt - q)
        if self.phase != 'on' and lag.max() > LAG_STOP:
            i = int(np.argmax(lag))
            return self.stop('%sの%sが目標から %.0f° 遅れたので止めました' % (LEG_JA[i // 3], JOINT_JA[i % 3], lag[i]))
        self.win.append(np.abs(iq))
        if len(self.win) > round(I_WIN / dt):
            self.win.pop(0)
            m = np.mean(self.win, 0)
            i = int(np.argmax(m))
            if m[i] > I_SOFT:
                self.stop('%sの%sの電流が %.1f A（%.2f s の平均）になったので止めました' % (LEG_JA[i // 3], JOINT_JA[i % 3], m[i], I_WIN))

    def next_group(self, iq):
        self.g += 1
        if self.g >= len(ORDER):
            self.corr = np.tile(STOP, 4) - self.found
            return self.move_to(np.tile(LIE, 4) - self.corr, 'pose')
        j = ORDER[self.g]
        self.phase = 'probe'
        self.ax = [dict(st='fast', v=0.0, cnt=0, base=PUSH[j] * iq[leg * 3 + j], x0=PUSH[j] * iq[leg * 3 + j], src=self.tgt[leg * 3 + j],
                        src0=self.tgt[leg * 3 + j], hit=0.0, fails=0, mv=None) for leg in range(4)]

    def move_to(self, goal, phase):
        T = max(1.0, float(np.abs(goal - self.tgt).max()) / V_MOVE)
        self.mv = [Move(self.tgt[i], goal[i], T) for i in range(12)]
        self.phase, self.t = phase, 0.0

    def probe(self, a, i, j, q, iq, dt):
        s, x, st = PUSH[j], PUSH[j] * iq, a['st']
        if st in ('fast', 'slow'):
            fast = st == 'fast'
            a['v'] = min((V_FAST if fast else V_SLOW)[j], a['v'] + ACC * dt)
            self.tgt[i] += s * a['v'] * dt
            self.tgtv[i] = s * a['v']
            near = s * (self.tgt[i] - a['src']) < SKIP[0 if fast else 1]
            if near:
                over = x - a['x0'] > THR_NEAR
            else:
                over = x - a['base'] > (THR_FAST if fast else THR_SLOW)
            over = over or s * (self.tgt[i] - q) > LAG_HIT
            if over and not fast and s * (q - a['hit']) < -SLOW_TOL:
                over, a['base'] = False, x
            if over:
                a['cnt'] += 1
            else:
                a['cnt'] = 0
                a['base'] += (x - a['base']) * min(1.0, dt / (EMA_FAST if fast or near else EMA_SLOW))
            if a['cnt'] >= HIT_N:
                self.tgt[i], self.tgtv[i] = q, 0.0
                if fast:
                    a.update(st='back', hit=q, mv=Move(q, q - s * BACK[j], BACK[j] / V_MOVE))
                else:
                    self.found[i] = q
                    to = q - STOP[0] if j == 0 else q - s * REL[j]
                    a.update(st='rel', mv=Move(q, to, abs(to - q) / V_MOVE))
            elif fast and s * (self.tgt[i] - a['src0']) > TRAVEL[j]:
                self.stop('%sの%sがストッパーに当たりません（%.0f° 進めました）' % (LEG_JA[i // 3], JOINT_JA[j], TRAVEL[j]))
            elif not fast and s * (self.tgt[i] - a['src']) > BACK[j] + OVER:
                a['fails'] += 1
                if a['fails'] > FAILS:
                    self.stop('%sの%sの当たりが定まりません' % (LEG_JA[i // 3], JOINT_JA[j]))
                else:
                    a.update(st='fast', cnt=0, base=x, x0=x, src=self.tgt[i])
        elif st in ('back', 'rel'):
            self.tgt[i], self.tgtv[i], end = a['mv'].step(dt)
            if end:
                if st == 'back':
                    a.update(st='slow', v=0.0, cnt=0, base=x, x0=x, src=self.tgt[i])
                else:
                    a['st'] = 'done'
