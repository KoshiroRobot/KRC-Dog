import argparse
import http.server
import importlib.util
import json
import os
import sys
import threading
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brain
import gait as G
import mpc as M
import simlib as S

_sp = importlib.util.spec_from_file_location('standup_runs', os.path.join(HERE, '04_standup.py'))
su = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(su)

CMD_DT = brain.DT
FPS = 60
PUSH_T, PUSH_SEE, PUSH_MAX = 0.2, 3.0, 400.0
WAY = ['前', '左前', '左', '左後ろ', '後ろ', '右後ろ', '右', '右前']
VEL_T = 0.6
KT0, BASE_MASS0 = S.KT.copy(), S.INFO['base_kg']
PARAMS = dict(mass=(round(S.INFO['total_kg'], 2), 12.0, 20.0), kt=(round(float(KT0.mean()), 3), 0.15, 0.45), eta=(S.ETA, 0.4, 1.0),
              imax=(S.I_MAX, 3.0, 8.0), mu=(0.8, 0.05, 2.0), kp=(12.0, 1.0, 40.0), kd=(0.15, 0.0, 0.5),
              comx=(0.0, -40.0, 40.0), comy=(-12.0, -40.0, 40.0))
MPCTROT_HW = True
COMCALB_HW = False
CC_FILE = os.path.join(HERE, '..', 'data', 'comcal_pc_sim.json')
RISE0 = 'back'
LINK_ERR = (OSError, ConnectionError, AssertionError, ValueError)


class Live:
    def __init__(self, hw_sim=False):
        self.lock = threading.Lock()
        self.hw, self.hw_sim = None, hw_sim
        self.model = mujoco.MjModel.from_xml_path(S.XML)
        self.ipos0 = self.model.body_ipos[self.model.body('base').id].copy()
        self.par = {k: v[0] for k, v in PARAMS.items()}
        self.log = []
        self.props = M.load_props()
        self.rise = RISE0
        self.brain = brain.Brain(self.props, self.par['kp'], self.par['kd'], rise=self.rise)
        self.brain.cc_load(CC_FILE)
        self.where, self.link, self.link_msg = 'pc', 'ok', ''
        self.world = 0
        self.dog = None
        self.reset()
        self.sub = round(CMD_DT / self.model.opt.timestep)
        self.rec_pc = ''
        self.tune_i = 0
        self.tune_wait = 0.0
        self.tune_vel = None
        threading.Thread(target=self.tune_loop, daemon=True).start()
        if not hw_sim:
            threading.Thread(target=self.pull_recs, daemon=True).start()

    def pull_recs(self):
        import importlib
        rec = importlib.import_module('18_hw_rec')
        seen = None
        while True:
            time.sleep(1.0)
            try:
                st = self.hw.state if (self.where == 'hw' and self.hw) else None
                name = (st or {}).get('hw', {}).get('rec') or ''
                if not name.endswith('.npz') or name == seen:
                    continue
                rec.get()
                if os.path.exists(os.path.join(rec.DST, name)):
                    seen, self.rec_pc = name, name
            except Exception as x:
                print('記録を写せません：', x, flush=True)

    def reset(self):
        d = self.dog = S.Dog(model=self.model)
        self.apply()
        d.d.qpos[:] = su.off_state()
        mujoco.mj_forward(d.m, d.d)
        d.on[:] = False
        d.tgt = d.q_deg()
        self.world += 1
        self.sens = S.Sensors(d, CMD_DT, seed=self.world)
        self.hoist, self.hand = S.Hoist(d), None
        self.want, self.want_at, self.meas = np.zeros(3), 0.0, np.zeros(3)
        self.push = None
        self.log = [r for r in self.log if r['r'] != '…']
        self.safe(lambda: self.brain.event({'do': 'home'}))
        self.st = self.brain.status()

    def apply(self):
        p, m = self.par, self.model
        m.body_mass[m.body('base').id] = BASE_MASS0 + p['mass'] - S.INFO['total_kg']
        m.body_ipos[m.body('base').id] = self.ipos0 + np.array([p['comx'], p['comy'], 0.0]) * 1e-3 * p['mass'] / float(m.body_mass[m.body('base').id])
        mujoco.mj_setConst(m, mujoco.MjData(m))
        S.KT, S.ETA, S.I_MAX = KT0 * (p['kt'] / KT0.mean()), p['eta'], p['imax']
        for g in self.dog.foot_g.values():
            m.geom_friction[g, 0] = p['mu']

    def set_param(self, k, v=None):
        if self.where == 'hw':
            return False
        with self.lock:
            old = dict(self.par)
            if k == '*':
                self.par = {n: x[0] for n, x in PARAMS.items()}
            elif k in PARAMS and isinstance(v, (int, float)) and np.isfinite(v):
                self.par[k] = float(np.clip(v, *PARAMS[k][1:]))
            else:
                return False
            self.apply()
            if (self.par['kp'], self.par['kd']) != (old['kp'], old['kd']):
                self.safe(lambda: self.brain.event({'gains': [self.par['kp'], self.par['kd']]}))
            if self.par['mass'] != old['mass']:
                self.props = M.body_props(self.model)
                self.safe(lambda: self.brain.event({'props': self.props}))
            return True

    def set_rise(self, kind):
        if self.where == 'hw':
            return bool(self.hw and kind in ('now', 'keep', 'back') and self.hw.send('rise_' + kind))
        if self.where != 'pc':
            return False
        with self.lock:
            if not self.brain.event({'rise': kind}):
                return False
            self.rise = kind
            self.st = self.brain.status()
            return True

    def set_balance(self, on):
        if self.where == 'hw':
            return False
        with self.lock:
            self.safe(lambda: self.brain.event({'bal': bool(on)}))
            self.st = self.brain.status()
            return True

    def local(self):
        b = brain.Brain(self.props, self.par['kp'], self.par['kd'], bal=self.st['bal'] if hasattr(self, 'st') else True, rise=self.rise)
        b.cc_load(CC_FILE)
        return b

    def set_where(self, where):
        if where not in ('pc', 'pi', 'hw') or self.link == 'connecting':
            return False
        if self.where == 'hw':
            st = self.hw.state if self.hw else None
            if where == 'hw' or (st and st['hw']['armed']):
                return False
            with self.lock:
                self.hw.close()
                self.hw, self.where = None, 'pc'
        if where == 'hw':
            self.link, self.link_msg = 'connecting', '実機につないでいます'

            def go_hw():
                import hwlink
                try:
                    h = hwlink.open_hw(log=lambda m: setattr(self, 'link_msg', m), sim=self.hw_sim)
                    if h.wait_state(8.0) is None:
                        h.close()
                        raise RuntimeError('受け口から様子が返ってきません')
                except Exception as x:
                    with self.lock:
                        self.link, self.link_msg = 'error', '実機につなげません：%s' % x
                    return
                with self.lock:
                    if self.where == 'pi':
                        self.use(self.local(), 'pc')
                    self.reset()
                    self.hw, self.where, self.link, self.link_msg = h, 'hw', 'ok', ''
            threading.Thread(target=go_hw, daemon=True).start()
            return True
        if where == 'pc':
            with self.lock:
                self.use(self.local(), 'pc')
            return True
        self.link, self.link_msg = 'connecting', 'ラズパイにつないでいます'

        def go():
            import pilink
            try:
                with self.lock:
                    props, kp, kd, bal = self.props, self.par['kp'], self.par['kd'], self.st['bal']
                b = pilink.open_remote(props, kp, kd, bal, log=lambda m: setattr(self, 'link_msg', m))
            except Exception as x:
                with self.lock:
                    self.link, self.link_msg = 'error', 'ラズパイにつなげません：%s' % x
                return
            with self.lock:
                self.use(b, 'pi')
        threading.Thread(target=go, daemon=True).start()
        return True

    def use(self, b, where):
        old = self.brain
        self.brain, self.where, self.link, self.link_msg = b, where, 'ok', ''
        if old is not b and hasattr(old, 'close'):
            old.close()
        if isinstance(old, brain.Brain):
            old.solver.close()
        self.reset()

    def safe(self, f):
        if self.where != 'pi':
            return f()
        try:
            return f()
        except LINK_ERR as x:
            self.where = 'pc'
            self.brain.close()
            self.brain = self.local()
            self.link, self.link_msg = 'error', 'ラズパイと切れたので、この PC の頭に戻して最初からにしました（%s）' % type(x).__name__
            self.reset()
            return None

    def can(self):
        return self.st['can']

    def shove(self, rel, n):
        if self.where == 'hw':
            return False
        rel, n = float(rel), float(n)
        if not (np.isfinite(rel) and np.isfinite(n)):
            return False
        with self.lock:
            if not self.can()['push']:
                return False
            n = float(np.clip(n, 0, PUSH_MAX))
            d = self.dog
            ang = rel + np.radians(d.tilt()[2])
            if self.push and self.push['row']['r'] == '…':
                self.push['row']['r'] = '続けて押した'
            mode = self.st['mode']
            what = dict(hold='立って', recover='立って', up='起き上がり中').get(mode) or ('歩いて' if np.abs(self.st['cmd']).max() > 0.02 else '足踏み')
            row = dict(a=what, w=WAY[round(rel / (np.pi / 4)) % 8], n=round(n), r='…', t=0.0)
            self.log = ([row] + self.log)[:5]
            self.push = dict(f=n * np.array([np.cos(ang), np.sin(ang)]), t=0.0, row=row)
        return True

    def push_step(self):
        p, d = self.push, self.dog
        b = d.m.body('base').id
        d.d.xfrc_applied[b, :2] = p['f'] if p and p['t'] < PUSH_T else 0
        if not p:
            return
        p['t'] += CMD_DT
        r, q, _ = d.tilt()
        row = p['row']
        row['t'] = round(max(row['t'], abs(r), abs(q)), 1)
        if row['r'] == '…':
            if self.st['mode'] == 'fall':
                row['r'] = '転んだ'
            elif p['t'] >= PUSH_SEE:
                row['r'] = '耐えた' if max(abs(r), abs(q)) < 10 and sum(d.contacts()[1].values()) < 5 else '崩れた'
        if p['t'] >= PUSH_SEE:
            self.push = None

    def velocity(self, vx, vy, wz):
        v = np.array([float(vx), float(vy), float(wz)])
        if not np.isfinite(v).all():
            return False
        if self.where == 'hw':
            return bool(self.hw and self.hw.vel(G.clip_cmd(*v)))
        with self.lock:
            self.want, self.want_at = G.clip_cmd(*v), time.perf_counter()
        return True

    def set_pose(self, h_mm, dx_mm, dy_mm=None, sy_mm=None, df_mm=None, lift_mm=None, spd=None):
        h, dx = float(h_mm) / 1000, float(dx_mm) / 1000
        dy, sy, df = [None if x is None else float(x) / 1000 for x in (dy_mm, sy_mm, df_mm)]
        if dy is None:
            sy = df = None
        if sy is None:
            df = None
        lift = None if lift_mm is None or spd is None or df is None else float(lift_mm) / 1000
        spd = None if lift is None else float(spd)
        if not all(x is None or np.isfinite(x) for x in (h, dx, dy, sy, df, lift, spd)):
            return False
        if self.where == 'hw':
            return bool(self.hw and self.hw.pose(h, dx, dy, sy, df, lift, spd))
        if self.where != 'pc':
            return False
        with self.lock:
            ok = self.brain.event({'pose': [x for x in (h, dx, dy, sy, df, lift, spd) if x is not None]})
            self.st = self.brain.status()
            return bool(ok)

    def set_gff(self, g):
        if not np.isfinite(g):
            return False
        if self.where == 'hw':
            return bool(self.hw and self.hw.gff(g))
        if self.where != 'pc':
            return False
        with self.lock:
            ok = self.brain.event({'gff': g})
            self.st = self.brain.status()
            return bool(ok)

    def set_soft(self, s):
        if self.where == 'hw':
            return bool(self.hw and self.hw.soft(s))
        if self.where != 'pc':
            return False
        with self.lock:
            ok = self.brain.event({'soft': s})
            self.st = self.brain.status()
            return bool(ok)

    def set_gset(self, s):
        if self.where == 'hw':
            return bool(self.hw and self.hw.gset(s))
        if self.where != 'pc':
            return False
        with self.lock:
            ok = self.brain.event({'gset': s})
            self.st = self.brain.status()
            return bool(ok)

    def set_kp(self, k):
        if not np.isfinite(k):
            return False
        if self.where == 'hw':
            return bool(self.hw and self.hw.kp(k))
        if self.where != 'pc':
            return False
        with self.lock:
            ok = self.brain.event({'kp': k})
            self.st = self.brain.status()
            return bool(ok)

    def tune_plan(self):
        try:
            with open(os.path.join(HERE, 'tune_plan.json'), encoding='utf-8') as f:
                return json.load(f)['items']
        except (OSError, ValueError, KeyError):
            return []

    def tune_next(self):
        items = self.tune_plan()
        st = self.hw.state if (self.where == 'hw' and self.hw) else self.st
        if not items or self.tune_i >= len(items) or not st or st.get('mode') != 'trot':
            return False
        it = items[self.tune_i]
        ok = True if 'h' not in it else self.set_pose(it['h'], it['dx'], it['rear'], it['sy'], it['front'], it.get('lift'), it.get('spd'))
        if ok and it.get('gff') is not None:
            ok = self.set_gff(float(it['gff']) / 100)
        if ok and it.get('kp') is not None:
            ok = self.set_kp(float(it['kp']))
        if ok and 'soft' in it:
            ok = self.set_soft(it['soft'])
        if ok and 'gset' in it:
            ok = self.set_gset(it['gset'])
        if ok:
            self.tune_i += 1
            v = it.get('vel')
            if v:
                x, y, w = [float(a) for a in v]
                nv = [x * G.VMAX['fwd' if x >= 0 else 'back'], y * G.VMAX['side'], w * G.VMAX['turn']]
                if self.tune_vel is not None and self.tune_vel != nv:
                    self.tune_wait = time.time() + 1.0
                self.tune_vel = nv
            elif self.tune_vel is not None:
                self.tune_vel = None
                self.velocity(0.0, 0.0, 0.0)
        try:
            d = os.path.join(HERE, '..', 'data', 'rec', 'dog'); os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, time.strftime('tune_%Y%m%d.jsonl')), 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(wall=time.time(), at=time.strftime('%H:%M:%S'), item=self.tune_i if ok else self.tune_i + 1, n=len(items), value=it, ok=bool(ok), where=self.where, mode=st.get('mode')), ensure_ascii=False) + '\n')
        except OSError:
            pass
        return bool(ok)

    def tune_loop(self):
        while True:
            time.sleep(0.1)
            v = self.tune_vel
            if v is None:
                continue
            st = self.hw.state if (self.where == 'hw' and self.hw) else self.st
            if not st or st.get('mode') != 'trot':
                self.tune_vel = None
                continue
            try:
                self.velocity(*((0.0, 0.0, 0.0) if time.time() < self.tune_wait else v))
            except Exception:
                pass

    def tune_state(self):
        items = self.tune_plan(); i = self.tune_i
        cur = items[i - 1] if 0 < i <= len(items) else None
        return dict(i=i, n=len(items), done=bool(items) and i >= len(items), cur=cur, next=items[i].get('why', '') if i < len(items) else '')

    def command(self, what, lead=None):
        dance = isinstance(what, str) and what.startswith(('dance_', 'show_'))
        lead = float(lead) if dance and isinstance(lead, (int, float)) and not isinstance(lead, bool) and np.isfinite(lead) else None
        if self.where == 'hw':
            h = self.hw
            st = h.state if h else None
            if not st or what not in ('cal', 'calgo', 'calstop', 'saveref', 'stand', 'sit', 'trot', 'trot1', 'trot2', 'trot3', 'trot4', 'trot5', 'trot6', 'trot7', 'trot8', 'trot9', 'trot10', 'trot11', 'trot12', 'trot13', 'trot14', 'trot15', 'trot16', 'trot17', 'trot18', 'trot19', 'trot20', 'trot21', 'trot22', 'trot23', 'trot24', 'trot25', 'trot26', 'trot27', 'trot28', 'comcal', 'diag', 'guard', 'trotx2', 'comcalx2', 'stop', 'estop', 'clear') + (('mpctrot',) if MPCTROT_HW else ()) + (('comcalb',) if COMCALB_HW else ()) + ((what,) if dance else ()) or (what != 'stand' and not st['can'].get(what)):
                return False
            if st['hw'].get('sim') and what == 'calgo':
                h.send('sim_up' if st['calp'] == 'lift' else 'sim_down')
                threading.Timer(2.8, lambda: h.send('calgo')).start()
                return True
            return h.send(what, lead) if dance else h.send(what)
        with self.lock:
            if what.startswith('cal') and self.hand:
                return False
            if not self.can().get(what):
                return False
            if what == 'home':
                self.reset()
                return True
            if what == 'calgo':
                self.hand = 'up' if self.st.get('calp') == 'lift' else 'down'
                (self.hoist.up if self.hand == 'up' else self.hoist.down)()
                return True
            ok = self.safe(lambda: self.brain.event({'do': what, 'lead': lead or 0.0} if dance else {'do': what}))
            self.st = self.brain.status()
            return bool(ok)

    def tick(self):
        d = self.dog
        if time.perf_counter() - self.want_at > VEL_T or self.st['mode'] != 'trot':
            self.want = np.zeros(3)
        self.push_step()
        b = d.m.body('base').id
        w = self.hoist.wrench(CMD_DT)
        d.d.xfrc_applied[b, :2] += w[:2]
        d.d.xfrc_applied[b, 2:] = w[2:]
        if (self.hand == 'up' and self.hoist.ready()) or (self.hand == 'down' and not self.hoist.on):
            self.hand = None
            self.safe(lambda: self.brain.event({'do': 'calgo'}))
        elif not self.hand and self.hoist.on and self.st['mode'] != 'cal':
            self.hoist.down()
        o = self.safe(lambda: self.brain.tick(self.sens.read(), self.want))
        if o is None:
            return
        brain.apply(d, o)
        self.st = self.brain.status()
        d.step(self.sub)
        c, s = np.cos(y := np.radians(d.tilt()[2])), np.sin(y)
        v = d.d.qvel
        now = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[5]])
        self.meas += (now - self.meas) * CMD_DT / 0.3

    def snapshot_hw(self):
        h = self.hw
        if h is None or not h.open or h.age() > 2.0:
            if h is not None:
                h.close()
            self.hw, self.where = None, 'pc'
            self.link, self.link_msg = 'error', '実機とのつなぎが切れました（ラズパイの側は、自分で止めて・戻して・切ります）'
            self.reset()
            return self.snapshot(1.0)
        st, d = h.state, self.dog
        d.show(np.array(st['q'], float))
        p = np.concatenate([d.d.xpos[1:], d.d.xquat[1:]], 1).ravel()
        return dict(p=np.round(p, 5).tolist(), s=st['s'] + ('（%s）' % st['why'] if st.get('why') and st['mode'] == 'off' else ''), par=self.par,
                    tilt=0.0, z=round(float(d.d.qpos[2]) * 1000 - S.R_FOOT * 1000), iq=st['iq'], can=st['can'], x=1.0, mode=st['mode'], bal=False,
                    cmd=st.get('cmd', [0, 0, 0]), meas=[0, 0, 0], head=self.head(), cal=st.get('cal'), calp=st.get('calp', ''), rise=st.get('rise', ''), pose=st.get('pose'),
                    cc=st.get('cc'), log=[], push=None, hw=st['hw'])

    def head(self):
        h = dict(where=self.where, link=self.link, msg=self.link_msg, rec_pc=self.rec_pc, tune=self.tune_state())
        if self.where == 'pi':
            h['pi_ms'], h['rtt_ms'] = round(self.brain.us / 1e3, 2), round(self.brain.rtt * 1e3, 1)
        return h

    def snapshot(self, speed):
        d = self.dog
        p = np.concatenate([d.d.xpos[1:], d.d.xquat[1:]], 1).ravel()
        r = d.tilt()
        st = self.st
        if self.hand:
            st = dict(st, s='キャリブレーション：' + ('持ち上げています' if self.hand == 'up' else '床に下ろしています'), can=dict(st['can'], calgo=False, calstop=False))
        return dict(p=np.round(p, 5).tolist(), s=st['s'] + ('（%s）' % st['why'] if st.get('why') and st['mode'] == 'off' else ''), par=self.par,
                    tilt=round(max(abs(r[0]), abs(r[1])), 1), z=round(float(d.d.qpos[2]) * 1000 - S.R_FOOT * 1000),
                    iq=np.round(np.abs(d.iq), 1).tolist(), can=st['can'], x=round(speed, 2), mode=st['mode'], bal=st['bal'],
                    cmd=st['cmd'], meas=np.round(self.meas, 3).tolist(), head=self.head(), cal=st.get('cal'), calp=st.get('calp', ''), rise=st.get('rise', ''), pose=st.get('pose'),
                    cc=st.get('cc'), log=self.log, push=np.round(self.push['f'], 1).tolist() if self.push and self.push['t'] < PUSH_T + 0.3 else None)


class Hub:
    def __init__(self, live):
        self.live, self.cond = live, threading.Condition()
        self.frame, self.seq, self.viewers = None, 0, 0

    def publish(self, snap):
        with self.cond:
            self.frame, self.seq = json.dumps(snap, ensure_ascii=False, separators=(',', ':')), self.seq + 1
            self.cond.notify_all()

    def loop(self):
        live, simt, t0, speed = self.live, 0.0, time.perf_counter(), 1.0
        mark = (t0, 0.0)
        while True:
            if self.viewers == 0:
                time.sleep(0.05)
                t0, simt, mark = time.perf_counter(), 0.0, (time.perf_counter(), 0.0)
                continue
            if live.where == 'hw':
                with live.lock:
                    snap = live.snapshot_hw()
                self.publish(snap)
                time.sleep(1 / 30)
                t0, simt, mark = time.perf_counter(), 0.0, (time.perf_counter(), 0.0)
                continue
            now = time.perf_counter()
            behind = (now - t0) - simt
            if behind > 0.25:
                t0 = now - simt - 1 / FPS
                behind = 1 / FPS
            n = int(behind / CMD_DT)
            if live.where == 'pi':
                n = min(n, 2)
            with live.lock:
                for _ in range(n):
                    live.tick()
                simt += n * CMD_DT
                if now - mark[0] >= 1.0:
                    speed, mark = (simt - mark[1]) / (now - mark[0]), (now, simt)
                snap = live.snapshot(speed)
            self.publish(snap)
            if live.where != 'pi':
                time.sleep(max(0.001, 1 / FPS - (time.perf_counter() - now)))
            elif n == 0:
                time.sleep(0.002)


def smooth(tri, crease=35.0):
    e = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fu = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-18)
    _, v = np.unique(np.round(tri.reshape(-1, 3) * 1e6).astype(np.int64), axis=0, return_inverse=True)
    v = v.ravel()
    order = np.argsort(v, kind='stable')
    _, first, cnt = np.unique(v[order], return_index=True, return_counts=True)
    gi = np.repeat(np.arange(len(cnt)), cnt)
    rep = cnt[gi]
    a = np.repeat(np.arange(len(order)), rep)
    start = np.repeat(first[gi], rep)
    b = start + (np.arange(len(a)) - np.repeat(np.cumsum(rep) - rep, rep))
    fa, fb = order[a] // 3, order[b] // 3
    ok = np.einsum('ij,ij->i', fu[fa], fu[fb]) > np.cos(np.radians(crease))
    out = np.zeros((len(order), 3))
    for k in range(3):
        out[:, k] = np.bincount(order[a[ok]], e[fb[ok], k], len(order))
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(n > 1e-18, out / np.maximum(n, 1e-18), np.repeat(fu, 3, 0))


def read_stl(f):
    raw = open(f, 'rb').read()
    k = int(np.frombuffer(raw, '<u4', 1, 80)[0])
    rec = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), k, 84)
    return rec['v'].astype(float)


def build_mesh(m):
    dst = os.path.join(S.OUT, 'live')
    os.makedirs(dst, exist_ok=True)
    fb, fj = os.path.join(dst, 'mesh.bin'), os.path.join(dst, 'mesh.json')
    if os.path.exists(fb) and os.path.exists(fj) and os.path.getmtime(fj) > max(os.path.getmtime(S.XML), os.path.getmtime(__file__)):
        return fb, json.load(open(fj))
    parts, rows, off = [], [], 0
    for b in range(1, m.nbody):
        for tone in ('dark', 'light'):
            f = os.path.join(S.OUT, 'mj', f'{m.body(b).name}_{tone}.stl')
            if not os.path.exists(f):
                continue
            tri = read_stl(f)
            nn = smooth(tri)
            buf = np.zeros(len(tri) * 3, np.dtype([('p', '<f4', 3), ('n', 'i1', 4)]))
            buf['p'] = tri.reshape(-1, 3)
            buf['n'][:, :3] = np.round(nn * 127)
            rows.append(dict(body=b - 1, tone=tone, first=off, count=len(buf)))
            off += len(buf)
            parts.append(buf)
    open(fb, 'wb').write(np.concatenate(parts).tobytes())
    json.dump(rows, open(fj, 'w'))
    return fb, rows


def dance_cuts():
    try:
        song, cuts = brain.GD.load()
        with open(brain.GD.PLAN, encoding='utf-8') as f:
            plan = json.load(f)
            shoot = plan.get('desk') or plan.get('shoot') or []
    except Exception:
        return []
    return [dict(k=c['button'], n=c['n'], name=c['name'], s=shoot.index(c['n']) if c['n'] in shoot else None,
                 tip='カット %d（%s・本体 %.1f 秒）：%s。大きさを決めた限界：%s。前後に余白の動きが付く（使うのは本体）' % (c['n'], 'トロット V27' if c['kind'] == 'trot' else '体の動き', c['beats'], c.get('motion', ''), c.get('limit', '')))
            for c in cuts if c['button'] in brain.FB_SET and c['n'] in shoot]


def make_handler(hub, mesh_bin, rows):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def send(self, body, kind, code=200):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split('?')[0]
            if p == '/stream':
                return self.stream()
            if p == '/mesh.bin':
                return self.send(open(mesh_bin, 'rb').read(), 'application/octet-stream')
            if p == '/mesh.json':
                return self.send(json.dumps(rows).encode(), 'application/json')
            if p == '/favicon.ico':
                return self.send(b'', 'image/x-icon', 404)
            page = open(os.path.join(HERE, 'live.html'), encoding='utf-8').read()
            page = page.replace('/*DEF*/{}', json.dumps({k: v[0] for k, v in PARAMS.items()})).replace('/*VMAX*/{}', json.dumps(G.VMAX))
            page = page.replace('/*DANCE*/[]', json.dumps(dance_cuts(), ensure_ascii=False))
            self.send(page.encode(), 'text/html; charset=utf-8')

        def do_POST(self):
            n = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(n)
            ok = False
            try:
                q = json.loads(body)
                if self.path == '/cmd':
                    ok = hub.live.command(q['do'], q.get('lead'))
                    if ok and str(q['do']).startswith('trot') and q['do'] != 'trot':
                        hub.live.tune_i, hub.live.tune_vel = 0, None
                elif self.path == '/vel':
                    ok = hub.live.velocity(q['vx'], q['vy'], q['wz'])
                elif self.path == '/balance':
                    ok = hub.live.set_balance(q['on'])
                elif self.path == '/rise':
                    ok = hub.live.set_rise(q['kind'])
                elif self.path == '/pose':
                    ok = hub.live.set_pose(q['h'], q['dx'], q.get('dy'), q.get('sy'), q.get('df'), q.get('lift'), q.get('spd'))
                elif self.path == '/tune':
                    ok = hub.live.tune_next()
                elif self.path == '/brain':
                    ok = hub.live.set_where(q['where'])
                elif self.path == '/push':
                    ok = hub.live.shove(q['rel'], q['n'])
                elif self.path == '/param':
                    ok = hub.live.set_param(q['k'], q.get('v'))
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            self.send(json.dumps(dict(ok=ok)).encode(), 'application/json', 200 if ok else 409)

        def stream(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            with hub.cond:
                hub.viewers += 1
            seq = -1
            try:
                while True:
                    with hub.cond:
                        hub.cond.wait_for(lambda: hub.seq != seq and hub.frame, timeout=2)
                        seq, frame = hub.seq, hub.frame
                    if frame:
                        self.wfile.write(b'data: ' + frame.encode() + b'\n\n')
                        self.wfile.flush()
            except OSError:
                pass
            finally:
                with hub.cond:
                    hub.viewers -= 1

    return H


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8811)
    ap.add_argument('--hw-sim', action='store_true', help='「実機」を、この PC の dog_hw.py --sim（シミュレーションのロボット）につなぐ（試験用）')
    a = ap.parse_args()
    live = Live(hw_sim=a.hw_sim)
    hub = Hub(live)
    mesh_bin, rows = build_mesh(live.dog.m)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(hub, mesh_bin, rows))
    srv.daemon_threads = True
    threading.Thread(target=hub.loop, daemon=True).start()
    srv.serve_forever()
