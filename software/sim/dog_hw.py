#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
import select
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

import brain
import calib
import gait as G
import mpc as M
import simlib as S

PORT = 8813
DT = brain.DT
CFG = json.load(open(os.path.join(HERE, 'hw_config.json'), encoding='utf-8'))
NODE = [n for l in S.LEGS for n in CFG['nodes'][l]]
SIGN = np.array([s for l in S.LEGS for s in CFG['sign'][l]], float)
LEG_OF = {n: l for l in S.LEGS for n in CFG['nodes'][l]}
LIE12 = np.tile(calib.LIE, 4)
AGE_ARMED, AGE_IDLE = 0.25, 0.6
JUMP_DEG = 3.0
IDLE_EXIT, LINK_LOST = 120.0, 1.5
ENC_N = 16384
RPC = 2 * np.pi / ENC_N
REF_TOL, REF_T, REF_STILL, REF_WAIT = 15.0, 0.8, 0.3, 2.0
NEED_IMAX, SET_IMAX, IMAX_ASK_T, IMAX_WAIT = 7.0, 7.4, 20.0, 8.0
MPCTROT_HW = True
COMCALB_HW = False
LAG_STAND, LAG_T = 12.0, 0.2
LAG_OFF = ('trot27', 'guard', 'trotx2')
CAL_GO_WAIT = 3.0
THERM_SIT, THERM_START = 85, 60
STAND = ('boot', 'up', 'hold', 'down')
WALK = ('trot', 'tstop')
UPRIGHT = ('boot', 'up', 'hold') + WALK
VEL_T = 0.6
HW_SPEED = 0.5
REF_PATH = os.path.join(HERE, '..', 'startup_ref.json')
REC_DIR = os.path.join(HERE, '..', 'rec')
REC_EVERY, REC_MAX, REC_TAIL = 2, 60000, 1.0
SES_PATH = os.path.join(HERE, '..', 'session_origin.json')
BOOT_TOL, UPTIME_WRAP = 5.0, 65536
try:
    VER = open(os.path.join(HERE, '..', '.hash'), encoding='utf-8').read().strip()
except OSError:
    VER = ''
KRCGUI_PORT = 8790
BAT = CFG.get('battery', {})
BAT_CELLS, BAT_WARN = int(BAT.get('cells', 6)), float(BAT.get('warn_cell_v', 3.5))
BAT_BUS, BAT_ADDR = int(BAT.get('i2c_bus', 1)), int(str(BAT.get('ina226_addr', '0x44')), 16)
IMU_ADDR, IMU_EVERY, IMU_OLD = 0x68, 0.01, 0.1
IMU_G, IMU_DPS = 9.80665 / 8192.0, 1.0 / 65.5
BAT_EVERY, BAT_OLD = 0.5, 3.0


def is_dance(what):
    return isinstance(what, str) and what.startswith(('dance_', 'show_')) and what in brain.FB_SET


def name_of(i):
    return '%sの%s' % (calib.LEG_JA[i // 3], calib.JOINT_JA[i % 3])


def wrapc(d):
    return int((int(d) + ENC_N // 2) % ENC_N) - ENC_N // 2


class Battery:
    def __init__(self, bus=BAT_BUS, addr=BAT_ADDR, every=BAT_EVERY):
        self.v, self.t = None, 0.0
        threading.Thread(target=self._run, args=(bus, addr, every), daemon=True).start()

    def _run(self, bus, addr, every):
        try:
            import fcntl
        except ImportError:
            return
        while True:
            try:
                f = os.open('/dev/i2c-%d' % bus, os.O_RDWR)
                try:
                    fcntl.ioctl(f, 0x0703, addr)
                    os.write(f, b'\x02')
                    d = os.read(f, 2)
                finally:
                    os.close(f)
                if len(d) == 2:
                    self.v, self.t = ((d[0] << 8) | d[1]) * 1.25e-3, time.time()
            except OSError:
                pass
            time.sleep(every)

    def read(self):
        return self.v if time.time() - self.t <= BAT_OLD else None


class Imu:
    def __init__(self, bus=BAT_BUS, addr=IMU_ADDR, every=IMU_EVERY):
        self.v, self.t, self.n, self.err = None, 0.0, 0, 0
        threading.Thread(target=self._run, args=(bus, addr, every), daemon=True).start()

    def _run(self, bus, addr, every):
        try:
            import fcntl
        except ImportError:
            return
        f, nxt = None, time.time()
        while True:
            try:
                if f is None:
                    f = os.open('/dev/i2c-%d' % bus, os.O_RDWR)
                    fcntl.ioctl(f, 0x0703, addr)
                    for reg, val in ((0x6B, 0x01), (0x19, 0x04), (0x1A, 0x03), (0x1B, 0x08), (0x1C, 0x08)):
                        os.write(f, bytes([reg, val]))
                    time.sleep(0.05)
                os.write(f, b'\x3b')
                d = os.read(f, 14)
                if len(d) == 14:
                    r = [int.from_bytes(d[k:k + 2], 'big', signed=True) for k in (0, 2, 4, 8, 10, 12)]
                    self.v = np.array([x * IMU_G for x in r[:3]] + [np.radians(x * IMU_DPS) for x in r[3:]])
                    self.t, self.n = time.time(), self.n + 1
            except OSError:
                self.err += 1
                if f is not None:
                    try:
                        os.close(f)
                    except OSError:
                        pass
                    f = None
                time.sleep(0.5)
            nxt = max(nxt + every, time.time())
            time.sleep(max(0.0, nxt - time.time()))

    def read(self):
        return self.v if time.time() - self.t <= IMU_OLD else None


class TxGuard:
    def __init__(self, sock, rig):
        self.sock, self.rig = sock, rig

    def send(self, frame):
        if self.rig.listen_only or not self.rig.tx_open:
            raise RuntimeError('送らないはずの所で CAN へ送ろうとした')
        self.rig.tx += 1
        return self.sock.send(frame)

    def __getattr__(self, k):
        return getattr(self.sock, k)


class KrcRig:
    def __init__(self, listen_only=False, krcbus=None, buses=None):
        if krcbus is None:
            sys.path.insert(0, os.path.expanduser('~'))
            import krcbus
        self.kb = krcbus
        self.listen_only, self.tx_open, self.tx = bool(listen_only), False, 0
        self.armed = False
        self.buses = []
        self.bus_of = {}
        self.dead = set()
        self._given = buses
        self.bat = Battery() if buses is None else None
        self.imu_r = Imu() if buses is None else None

    def scan(self, listen=1.2):
        notes = []
        if self._given is not None:
            cand = self._given
        else:
            cand = []
            for name in sorted(x for x in os.listdir('/sys/class/net') if x.startswith('can')):
                try:
                    if open('/sys/class/net/%s/operstate' % name).read().strip() == 'down':
                        subprocess.run(['sudo', '-n', 'ip', 'link', 'set', name, 'up', 'type', 'can', 'bitrate', '1000000'], check=True, timeout=5)
                        subprocess.run(['sudo', '-n', 'ip', 'link', 'set', name, 'txqueuelen', '1000'], check=True, timeout=5)
                    cand.append(self.kb.KrcBus([], rate=1 / DT, iface=name))
                except (OSError, subprocess.SubprocessError) as x:
                    notes.append('%s を開けません（%s）' % (name, x))
        end = time.time() + listen
        while time.time() < end:
            for b in cand:
                b._drain(time.time() + 0.02)
        self.buses, self.bus_of = [], {}
        for b in cand:
            seen = sorted({n for (n, _i) in b.tlm if n in LEG_OF})
            for n in seen:
                if n in self.bus_of:
                    notes.append('ノード %d が 2 つの口（%s・%s）に居ます' % (n, self.bus_of[n].iface, b.iface))
            if not seen:
                continue
            legs = sorted({LEG_OF[n] for n in seen})
            if len(legs) > 1:
                notes.append('%s に脚が混ざっています（ノード %s）' % (b.iface, seen))
            if self._given is None:
                b.sock.close()
                b = self.kb.KrcBus(seen, rate=1 / DT, iface=b.iface)
            b.sock = TxGuard(b.sock, self)
            self.buses.append(b)
            for n in seen:
                self.bus_of[n] = b
        miss = [n for n in NODE if n not in self.bus_of]
        if miss:
            notes.append('基板が見つかりません：ノード %s' % miss)
        return notes

    def layout(self):
        return {b.iface: list(b.order) for b in self.buses}

    def wait(self, deadline):
        while True:
            live = [b for b in self.buses if b.iface not in self.dead]
            left = deadline - time.time()
            try:
                r = select.select([b.sock for b in live], [], [], max(left, 0.0))[0] if live else []
            except (OSError, ValueError):
                r = [b.sock for b in live]
            for b in live:
                if b.sock in r:
                    try:
                        b._drain(time.time() + 0.0002)
                    except OSError:
                        self.dead.add(b.iface)
            if left <= 0:
                return
            if not live:
                time.sleep(left)
                return

    def read(self):
        now = time.time()
        pos, iq, age = np.full(12, np.nan), np.zeros(12), np.full(12, np.inf)
        for i, n in enumerate(NODE):
            b = self.bus_of.get(n)
            if b is None:
                continue
            a = b.axes[n]
            if self.armed and a.fb_count and now - a.fb_t <= AGE_ARMED:
                pos[i], iq[i], age[i] = a.pos, a.iq, now - a.fb_t
            else:
                p, t = b.pos_true_t(n, max_age=1.0)
                if p is not None:
                    pos[i], age[i] = p, now - t
        return pos, iq, age

    def enc_pairs(self):
        now = time.time()
        cnt, enc, seq = [None] * 12, [None] * 12, [0] * 12
        for i, n in enumerate(NODE):
            b = self.bus_of.get(n)
            if b is None:
                continue
            d6, d1 = b.tlm.get((n, 6)), b.tlm.get((n, 1))
            if d6 is not None and len(d6) >= 4 and now - b.tlm_t.get((n, 6), 0) <= 1.0:
                c = (d6[0] << 24) | (d6[1] << 16) | (d6[2] << 8) | d6[3]
                cnt[i] = c - (1 << 32) if c >= (1 << 31) else c
            if d1 is not None and len(d1) >= 6 and now - b.tlm_t.get((n, 1), 0) <= 1.0:
                enc[i] = ((d1[4] << 8) | d1[5]) % ENC_N
            seq[i] = b.tlm_n.get((n, 6), 0)
        return cnt, enc, seq

    def enc_dir(self):
        out = [None] * 12
        for i, n in enumerate(NODE):
            b = self.bus_of.get(n)
            d = None if b is None else b.tlm.get((n, 8))
            if d is not None and len(d) >= 4:
                out[i] = -1 if d[3] == 0xFF else 1
        return out

    def therm(self):
        now = time.time()
        out = [None] * 12
        for i, n in enumerate(NODE):
            b = self.bus_of.get(n)
            d = None if b is None else b.tlm.get((n, 4))
            if d is not None and len(d) >= 1 and now - b.tlm_t.get((n, 4), 0) <= 2.0:
                out[i] = int(d[0])
        return out

    def vbat(self):
        return None if self.bat is None else self.bat.read()

    def imu(self):
        return None if self.imu_r is None else self.imu_r.read()

    def imax(self):
        out = [None] * 12
        for i, n in enumerate(NODE):
            r = self.bus_of[n].param_reported(n, 1) if n in self.bus_of else None
            out[i] = None if r is None else float(r[0])
        return out

    def set_imax(self, idx, amps):
        self.tx_open = True
        try:
            for i in idx:
                n = NODE[i]
                try:
                    self.bus_of[n].set_param(n, 1, amps)
                    time.sleep(0.002)
                except OSError:
                    self.dead.add(self.bus_of[n].iface)
        finally:
            self.tx_open = self.armed

    def boots(self):
        now = time.time()
        return [None if n not in self.bus_of or self.bus_of[n].axes[n].uptime_s is None else now - self.bus_of[n].axes[n].uptime_s for n in NODE]

    def alive(self):
        now = time.time()
        return [bool(n in self.bus_of and any(now - t <= self.kb.BOARD_FRESH_S for (m, _i), t in self.bus_of[n].tlm_t.items() if m == n)) for n in NODE]

    def tripped(self):
        return [self.bus_of[n].is_tripped(n) if n in self.bus_of else None for n in NODE]

    def reboots(self):
        out = []
        for n in NODE:
            b = self.bus_of.get(n)
            if b is not None and b.axes[n].take_reboot():
                out.append(n)
        return out

    def arm_why(self, ask=False, final=True):
        why = []
        if self.listen_only and not ask:
            return ['聞くだけで立ち上げています（--listen-only）']
        try:
            socket.create_connection(('127.0.0.1', KRCGUI_PORT), timeout=0.2).close()
            why.append('krcgui（モーターの GUI・8790）が動いています。止めてから（2 つが同時に指令を出すと取り合う）')
        except OSError:
            pass
        if self.dead:
            why.append('CAN の口が外れています：%s' % sorted(self.dead))
        al = self.alive()
        for i, n in enumerate(NODE):
            b = self.bus_of.get(n)
            if b is None or not al[i]:
                why.append('%s（ノード %d）の基板が見えません' % (name_of(i), n))
                continue
            st, _sc, w = b.scale_of(n)
            if st != 'ok':
                why.append('%s：%s' % (name_of(i), w))
            w = self.kb.cal_why(b.cal_of(n))
            if w:
                why.append('%s：%s' % (name_of(i), w))
            w = b.board_mode_why(n, final=final)
            if w and w != self.kb.BOARD_MODE_WAIT:
                why.append('%sの%s' % (name_of(i), w))
        return why

    def arm(self):
        for b in self.buses:
            b._drain_now()
        why = self.arm_why()
        if why:
            return why
        self.tx_open = True
        try:
            before = {n: self.bus_of[n].axes[n].fb_count for n in NODE}
            for b in self.buses:
                b._special(0xFC)
                for n in b.order:
                    b.tlm.pop((n, 6), None)
                    b.tlm_t.pop((n, 6), None)
            end = time.time() + 0.3
            while time.time() < end and not all((n, 6) in self.bus_of[n].tlm for n in NODE):
                self.wait(min(end, time.time() + 0.01))
            bad = []
            for i, n in enumerate(NODE):
                b = self.bus_of[n]
                a = b.axes[n]
                pt, w = b.pos_gate(n, since_fb=before[n])
                if w is None and a.tripped is True:
                    w = '遮断しています（「遮断を解除」を押してから）'
                if w is not None:
                    bad.append('%s：%s' % (name_of(i), w))
                else:
                    a.p, a.v, a.kp, a.kd, a.t = pt, 0.0, 0.0, 0.0, 0.0
            if bad:
                for b in self.buses:
                    b._special(0xFD)
                return bad
            self.armed = True
            return []
        except OSError as x:
            return ['CAN へ送れません（%s）' % x]
        finally:
            self.tx_open = self.armed

    def send(self, p, v, kp, kd, t):
        for i, n in enumerate(NODE):
            self.bus_of[n].set(n, p=float(p[i]), v=float(v[i]), kp=float(kp[i]), kd=float(kd[i]), t=float(t[i]))
        for b in self.buses:
            if b.iface in self.dead:
                continue
            try:
                for n in b.order:
                    b._send(0x100 + n, b._mit(b.axes[n]))
            except OSError:
                self.dead.add(b.iface)

    def _each(self, f):
        self.tx_open = True
        try:
            for b in self.buses:
                try:
                    f(b)
                except OSError:
                    self.dead.add(b.iface)
        finally:
            self.tx_open = False

    def disarm(self):
        def out(b):
            try:
                b._drain_now()
            except OSError:
                pass
            b._special(0xFD)
        self.armed = False
        self._each(out)

    def estop(self):
        self.armed = False
        self._each(lambda b: b._send(self.kb.ID_ESTOP, b'\x00'))
        self._each(lambda b: b.estop())

    def clear(self):
        self._each(lambda b: b.clear())


class SimRig:
    def __init__(self, realtime=True, seed=0, enc_c=None, qpos=None, imax=None):
        import importlib.util
        import mujoco
        sp = importlib.util.spec_from_file_location('standup_runs', os.path.join(HERE, '04_standup.py'))
        su = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(su)
        self.mj, self.realtime = mujoco, realtime
        self.dog = d = S.Dog()
        d.d.qpos[:] = su.off_state() if qpos is None else qpos
        mujoco.mj_forward(d.m, d.d)
        d.on[:] = False
        d.tgt = d.q_deg()
        rng = np.random.default_rng(seed)
        self.enc_c = rng.integers(0, ENC_N, 12) if enc_c is None else np.asarray(enc_c)
        self.n = 0
        self.boot_t = 1000.0 * (seed + 1)
        self._imax = [7.4] * 12 if imax is None else list(imax)
        self._therm = [30] * 12
        v = os.environ.get('KRCDOG_SIM_VBAT', '25.2')
        self._vbat = None if v == 'none' else float(v)
        self._imu = None
        self.zb = d.q_deg() + rng.uniform(-8, 8, 12)
        self.hoist = S.Hoist(d)
        self.sub = round(DT / d.m.opt.timestep)
        self.bid = d.m.body('base').id
        self.listen_only, self.armed, self.tx, self.dead = False, False, 0, set()
        self.iq = np.zeros(12)

    def scan(self, listen=0.0):
        return ['シミュレーションのロボット（実機ではない）']

    def layout(self):
        return {'sim%d' % k: CFG['nodes'][l] for k, l in enumerate(S.LEGS)}

    def wait(self, deadline):
        d = self.dog
        d.d.xfrc_applied[self.bid] = self.hoist.wrench(DT)
        d.iq_sum[:], d.imu_sum[:], d.imu_n = 0, 0, 0
        d.step(self.sub)
        self.n += 1
        self.iq = d.iq_sum / max(d.imu_n, 1)
        g = d.imu_sum / max(d.imu_n, 1)
        self._imu = np.r_[brain.RR @ g[3:], brain.RR @ g[:3]]
        if self.realtime:
            left = deadline - time.time()
            if left > 0:
                time.sleep(left)

    def read(self):
        return SIGN * np.radians(self.dog.q_deg() - self.zb) * S.N, SIGN * self.iq, np.zeros(12)

    def enc_pairs(self):
        q = self.dog.q_deg()
        cnt = np.round(SIGN * np.radians(q - self.zb) * S.N / RPC).astype(int)
        enc = (-np.round(SIGN * np.radians(q) * S.N / RPC).astype(int) + self.enc_c) % ENC_N
        return cnt.tolist(), enc.tolist(), [self.n // 20] * 12

    def enc_dir(self):
        return [-1] * 12

    def boots(self):
        return [self.boot_t] * 12

    def therm(self):
        return list(self._therm)

    def vbat(self):
        return self._vbat

    def imu(self):
        return self._imu

    def imax(self):
        return list(self._imax)

    def set_imax(self, idx, amps):
        self.tx += len(idx)
        for i in idx:
            self._imax[i] = amps

    def alive(self):
        return [True] * 12

    def tripped(self):
        return [False] * 12

    def reboots(self):
        return []

    def arm_why(self, ask=False, final=True):
        return []

    def arm(self):
        self.dog.tgt, self.dog.tgtv = self.dog.q_deg(), np.zeros(12)
        self.dog.kp[:], self.dog.kd[:], self.dog.ff[:] = 0, 0, 0
        self.dog.on[:] = True
        self.armed = True
        return []

    def send(self, p, v, kp, kd, t):
        d = self.dog
        self.tx += 12
        v0 = d.tgtv
        d.tgt, d.tgtv = np.degrees(SIGN * p / S.N) + self.zb, np.degrees(SIGN * v / S.N)
        d.kp, d.kd, d.ff = np.array(kp, float), np.array(kd, float), SIGN * t
        d.ext = [(d.tgtv - v0) / DT, 0.0, 1.5 * DT] if getattr(self, 'interp', False) else None

    def disarm(self):
        self.dog.on[:] = False
        self.armed = False

    estop = disarm

    def clear(self):
        pass

    def hand(self, way):
        (self.hoist.up if way == 'up' else self.hoist.down)()


class Core:
    def __init__(self, rig, ref_path=REF_PATH, ses_path=None, rec_dir=None):
        self.rig = rig
        self.rec_dir = rec_dir if rec_dir is not None else os.path.join(os.path.dirname(ref_path), 'rec')
        self.rec, self.rec_what, self.rec_end, self.rec_last = [], '', None, ''
        self.rec_th, self.rec_live, self.rec_part, self.rec_t0, self.rec_s0, self.rec_k0 = [], False, 0, 0.0, 0.0, 0
        self.rec_t0, self.rec_k0, self.rec_th = 0.0, 0, []
        self.ses_path = ses_path if ses_path is not None else os.path.join(os.path.dirname(ref_path), 'session_origin.json')
        self.ref_path, self.ref, self.ref_dev, self.ref_note = ref_path, None, None, ''
        try:
            self.ref = json.load(open(ref_path, encoding='utf-8'))
        except (OSError, ValueError):
            pass
        self.origin, self.k0, self.corr_seen = 'none', None, None
        self.es = [None] * 12
        self.es_prev, self.es_base, self.es_seq, self.es_vote = [None] * 12, [None] * 12, [-1] * 12, [0] * 12
        self.save = None
        self.ses_saved = True
        self.cal_go_k = None
        self.imax_ask, self.prep, self.lag_n = 0.0, None, 0
        self.brain = brain.Brain(M.load_props(), bal=False, rise='back')
        if MPCTROT_HW:
            self.brain.mit_solver = M.Worker(M.load_props(), block=False)
        self.brain.cc_load(os.path.join(os.path.dirname(ref_path), 'comcal.json'))
        self.off = None
        self.q, self.iq = LIE12.copy(), np.zeros(12)
        self.prev = None
        self.note, self.us, self.k = '', 0.0, 0
        self.want, self.want_k = np.zeros(3), -10 ** 9
        self.sit_after = False
        self.notes = rig.scan()

    def event(self, e):
        what, b = e.get('do'), self.brain
        if what in ('rise_now', 'rise_keep', 'rise_back'):
            return b.mode == 'off' and not self.rig.armed and bool(b.event({'rise': what[5:]}))
        if what == 'sit':
            if b.mode in WALK:
                b.event({'do': 'stop'})
                self.sit_after = True
                return True
            return bool(b.event({'do': 'sit'}))
        if what in ('trot', 'trot1', 'trot2', 'trot3', 'trot4', 'trot5', 'trot6', 'trot7', 'trot8', 'trot9', 'trot10', 'trot11', 'trot12', 'trot13', 'trot14', 'trot15', 'trot16', 'trot17', 'trot18', 'trot19', 'trot20', 'trot21', 'trot22', 'trot23', 'trot24', 'trot25', 'trot26', 'trot27', 'trot28', 'comcal', 'diag', 'guard', 'trotx2', 'comcalx2') or (what == 'mpctrot' and MPCTROT_HW) or (what == 'comcalb' and COMCALB_HW) or is_dance(what):
            if not self.rig.armed or self.sit_after or not b.event({'do': what, 'lead': e.get('lead')} if is_dance(what) else {'do': what}):
                return False
            self.want, self.note, self.lag_n = np.zeros(3), '', 0
            self.rec_what = 'dance' if is_dance(what) else what if what in ('comcal', 'diag', 'comcalb', 'guard', 'comcalx2') else 'trot'
            return True
        if what == 'stop':
            return bool(b.event({'do': 'stop'}))
        if what == 'stand':
            why = self.stand_why()
            if why:
                self.note = '起き上がれません：' + why
                return False
            im = self.rig.imax()
            if any(x is None for x in im):
                self.note = '起き上がれません：%sの電流の上限がまだ読めていません（数秒待つ）' % name_of([x is None for x in im].index(True))
                return False
            low = [i for i in range(12) if im[i] < NEED_IMAX]
            if not low:
                return self.go_stand()
            if time.time() - self.imax_ask > IMAX_ASK_T:
                self.imax_ask = time.time()
                self.note = ('電流の上限が低い基板が %d 枚あります（ノード %s・いま %.1f A。起き上がりには膝で 4〜6 A 要る）。'
                             'もう一度「起き上がる」を押すと、この %d 枚を %.1f A に上げてから起き上がります（基板の電源を切ると元に戻ります）'
                             % (len(low), '・'.join(str(n) for n in sorted(NODE[i] for i in low)), min(im[i] for i in low), len(low), SET_IMAX))
                return False
            self.rig.set_imax(low, SET_IMAX)
            self.prep, self.imax_ask = dict(t=time.time(), low=low), 0.0
            self.note = '電流の上限を %.1f A に上げています（%d 枚）' % (SET_IMAX, len(low))
            return True
        if what == 'saveref':
            why = self.save_why()
            if why:
                self.note = why
                return False
            self.save, self.note = dict(q=[], enc=[]), '起動時姿勢を記録しています（動かさないでください）'
            return True
        if what in ('cal', 'calgo', 'calstop'):
            if what == 'cal':
                if self.off is None:
                    self.note = '基板の位置がまだ読めていません'
                    return False
                why = self.rig.arm_why(final=False)
                if why:
                    self.note = '通電できません：' + ' ／ '.join(why[:3]) + (' ほか %d 件' % (len(why) - 3) if len(why) > 3 else '')
                    return False
                self.note = ''
            if what == 'calgo' and b.mode == 'cal' and b.cal is not None and b.cal.phase == 'lift':
                if self.cal_go_k is None:
                    self.cal_go_k = self.k
                return True
            if what == 'calstop' and self.cal_go_k is not None:
                self.cal_go_k = None
                self.note = '止めました（通電していません・原点は前のまま）'
                return bool(b.cal.stop('止めました（原点は前のまま）'))
            return bool(b.event({'do': what}))
        if what in ('estop', 'clear') and self.rig.listen_only:
            self.note = '聞くだけで立ち上げているので送りません'
            return False
        if what == 'estop':
            self.rig.estop()
            self.drop('非常停止しました（「遮断を解除」で戻す）')
            return True
        if what == 'clear':
            if self.rig.armed:
                return False
            self.rig.clear()
            self.note = ''
            return True
        if what in ('sim_up', 'sim_down') and hasattr(self.rig, 'hand'):
            self.rig.hand(what[4:])
            return True
        return False

    def vel(self, v):
        v = np.asarray(v, float).ravel()
        if v.shape != (3,) or not np.isfinite(v).all():
            return False
        cap = getattr(self.brain, 'hwv', None)
        if cap:
            n = np.array([v[0] / G.VMAX['fwd' if v[0] >= 0 else 'back'], v[1] / G.VMAX['side'], v[2] / G.VMAX['turn']])
            c = np.array([cap['fwd' if v[0] >= 0 else 'back'], cap['side'], cap['turn']])
            w = n * c * getattr(self.brain, 'spd', 1.0)
            self.want, self.want_k = w / max(1.0, float(np.linalg.norm(w / c))), self.k
            return True
        self.want, self.want_k = G.clip_cmd(*v) * HW_SPEED * getattr(self.brain, 'spd', 1.0), self.k
        return True

    def pose(self, p):
        try:
            return bool(self.brain.event({'pose': [float(x) for x in p[:7]]}))
        except (TypeError, ValueError, IndexError):
            return False

    def gff(self, g):
        try:
            return bool(self.brain.event({'gff': float(g)}))
        except (TypeError, ValueError):
            return False

    def soft(self, s):
        try:
            return bool(self.brain.event({'soft': None if s is None else [float(s[0]), float(s[1])]}))
        except (TypeError, ValueError, IndexError):
            return False

    def gset(self, s):
        try:
            return bool(self.brain.event({'gset': [None if s[0] is None else float(s[0]), float(s[1]), float(s[2])]}))
        except (TypeError, ValueError, IndexError):
            return False

    def kp(self, k):
        try:
            return bool(self.brain.event({'kp': float(k)}))
        except (TypeError, ValueError):
            return False

    def stand_why(self):
        if self.rig.armed or self.brain.mode != 'off' or self.save is not None or self.prep is not None:
            return 'ほかのことをしている最中です'
        if self.off is None or self.origin == 'none':
            return '原点がありません（キャリブレーションをするか、起動時姿勢に置いてつなぎ直す）'
        why = self.rig.arm_why(final=False)
        if why:
            return ' ／ '.join(why[:3]) + (' ほか %d 件' % (len(why) - 3) if len(why) > 3 else '')
        th = self.rig.therm()
        hot = [i for i in range(12) if th[i] is not None and th[i] > THERM_START]
        if hot:
            return '%sの基板の熱の見積もりが %d %% です（%d %% 以下に冷めるまで待つ）' % (name_of(hot[0]), th[hot[0]], THERM_START)
        return None

    def go_stand(self):
        b = self.brain
        if not b.event({'do': 'stand'}):
            self.note = '起き上がれません：' + (b.why or '頭が断りました')
            return False
        self.note, self.lag_n = '', 0
        return True

    def prep_step(self):
        im = self.rig.imax()
        if all(im[i] is not None and im[i] >= NEED_IMAX for i in self.prep['low']):
            self.prep = None
            why = self.stand_why()
            if why:
                self.note = '起き上がれません：' + why
            else:
                self.go_stand()
        elif time.time() - self.prep['t'] > IMAX_WAIT:
            bad = [i for i in self.prep['low'] if im[i] is None or im[i] < NEED_IMAX]
            self.prep = None
            self.note = '起き上がれません：電流の上限が上がりません（%s）' % '・'.join(name_of(i) for i in bad)

    def save_why(self):
        if self.save is not None:
            return '記録している最中です'
        if self.rig.armed or self.brain.mode != 'off':
            return '切ってから押してください（通電している間は記録しません）'
        if self.origin != 'cal':
            return '先にキャリブレーションをしてください（この電源の間にストッパーで出した原点が要ります）'
        enc = self.rig.enc_pairs()[1]
        if any(x is None for x in enc):
            return '%sのエンコーダの角度が読めません' % name_of([x is None for x in enc].index(True))
        unk = [name_of(i) for i in range(12) if self.es[i] is None]
        if unk:
            return 'エンコーダの向き（基板の較正の値）がまだ読めていません：%s' % '・'.join(unk)
        bad = [name_of(i) for i in range(12) if self.es_vote[i] != 0 and (self.es_vote[i] > 0) != (self.es[i] > 0)]
        if bad:
            return 'エンコーダの向きが、動きから見た向きと合いません：%s（記録しません）' % '・'.join(bad)
        return None

    def learn(self):
        self.es = self.rig.enc_dir()
        cnt, enc, seq = self.rig.enc_pairs()
        for i in range(12):
            if cnt[i] is None or enc[i] is None or seq[i] == self.es_seq[i]:
                continue
            self.es_seq[i] = seq[i]
            p, self.es_prev[i] = self.es_prev[i], (cnt[i], enc[i])
            if p is None or abs(cnt[i] - p[0]) > 6 or abs(wrapc(enc[i] - p[1])) > 6:
                continue
            b = self.es_base[i]
            if b is None:
                self.es_base[i] = (cnt[i], enc[i])
                continue
            dc, de = cnt[i] - b[0], wrapc(enc[i] - b[1])
            if not 400 <= abs(wrapc(dc)) <= ENC_N // 2 - 400:
                continue
            same, opp = abs(wrapc(dc - de)), abs(wrapc(dc + de))
            if min(same, opp) < 80 < 300 < max(same, opp):
                self.es_vote[i] += 1 if same < opp else -1
            self.es_base[i] = (cnt[i], enc[i])

    def from_ref(self, pos):
        r = self.ref
        if not r:
            return None
        if r.get('sign') != SIGN.tolist() or r.get('node') != NODE:
            self.ref_note = '起動時姿勢の記録は、モーターの向き・ノードの設定がいまと違うので使いません（記録し直す）'
            return None
        enc = self.rig.enc_pairs()[1]
        if any(x is None for x in enc) or any(x is None for x in self.rig.enc_dir()):
            return 'wait'
        if list(self.rig.enc_dir()) != list(r['es']):
            self.ref_note = '起動時姿勢の記録は、基板のエンコーダの向きが記録のときと違うので使いません（記録し直す）'
            return None
        dj = SIGN * np.degrees(np.array([r['es'][i] * wrapc(enc[i] - r['enc'][i]) for i in range(12)]) * RPC) / S.N
        i = int(np.argmax(np.abs(dj)))
        if abs(dj[i]) > REF_TOL:
            self.ref_note = '起動時姿勢の記録から%sが %.0f° ずれています（起動時姿勢に置いてつなぎ直すか、キャリブレーションを）' % (name_of(i), abs(dj[i]))
            return None
        self.ref_note = ''
        return np.array(r['q'], float) + dj - SIGN * np.degrees(pos) / S.N, float(abs(dj[i]))

    def from_session(self, pos):
        try:
            s = json.load(open(self.ses_path, encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if s.get('sign') != SIGN.tolist() or s.get('node') != NODE or s.get('origin') not in ('cal', 'ref'):
            return None
        bt = self.rig.boots()
        if any(x is None for x in bt):
            return 'wait'
        for a, b in zip(bt, s['boot']):
            if abs((a - b + UPTIME_WRAP / 2) % UPTIME_WRAP - UPTIME_WRAP / 2) > BOOT_TOL:
                return None
        return np.array(s['off'], float), s['origin']

    def save_session(self):
        bt = self.rig.boots()
        if self.off is None or self.origin == 'none' or any(x is None for x in bt):
            return False
        s = dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), origin=self.origin, off=np.round(self.off + self.brain.zero, 4).tolist(),
                 boot=[round(float(x), 1) for x in bt], sign=SIGN.tolist(), node=NODE)
        try:
            tmp = self.ses_path + '.tmp'
            json.dump(s, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(tmp, self.ses_path)
            return True
        except OSError:
            return False

    def save_step(self):
        s, b = self.save, self.brain
        if self.rig.armed or b.mode != 'off' or self.origin != 'cal':
            self.save, self.note = None, '記録をやめました（通電した・原点が変わった）'
            return
        enc = self.rig.enc_pairs()[1]
        if any(x is None for x in enc):
            self.save, self.note = None, '記録をやめました（エンコーダの角度が読めない）'
            return
        s['q'].append(self.q + b.zero)
        s['enc'].append(enc)
        if len(s['q']) < round(REF_T / DT):
            return
        q, e = np.array(s['q']), np.array(s['enc'])
        de = np.array([[wrapc(x - e[0, i]) for i, x in enumerate(row)] for row in e])
        move = max(float(np.ptp(q, axis=0).max()), float(np.degrees(np.ptp(de, axis=0).max() * RPC) / S.N))
        self.save = None
        if move > REF_STILL:
            self.note = '記録しませんでした：動いています（%.1f s の間に %.2f°）' % (REF_T, move)
            return
        ref = dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), q=np.round(q.mean(0), 3).tolist(), enc=[int(round(e[0, i] + de[:, i].mean())) % ENC_N for i in range(12)],
                   es=[int(x) for x in self.es], sign=SIGN.tolist(), node=NODE)
        try:
            tmp = self.ref_path + '.tmp'
            json.dump(ref, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(tmp, self.ref_path)
        except OSError as x:
            self.note = '記録を書けませんでした（%s）' % x
            return
        self.ref, self.ref_note = ref, ''
        self.note = '起動時姿勢を記録しました（%s）。次からは、この姿勢に置いてつなげば原点が出ます' % ref['when']

    def lost(self):
        b = self.brain
        if b.mode in WALK:
            b.event({'do': 'stop'})
            self.sit_after, self.note = True, '画面とのつなぎが切れたので、止まって伏せて切りました'
            return
        if b.mode in ('boot', 'up', 'hold') and b.event({'do': 'sit'}):
            self.note = '画面とのつなぎが切れたので、伏せて切りました'
            return
        if b.mode != 'cal':
            return
        if b.cal.phase == 'down':
            b.cal.go()
            self.note = '画面とのつなぎが切れたので、力を抜いて切りました'
        else:
            b.cal.stop('画面とのつなぎが切れたので止めました（原点は前のまま）')

    def drop(self, why):
        b = self.brain
        b.mode, b.cal, b.on = 'off', None, False
        b.why = why
        self.cal_go_k = None
        self.sit_after = False
        self.note, self.prev = why, None

    def stop(self, why):
        b = self.brain
        if b.mode == 'cal' and b.cal.stop(why):
            self.note = why
        elif b.mode in WALK:
            b.event({'do': 'stop'})
            if not self.sit_after:
                self.sit_after, self.note = True, why + '（止まって、伏せて切ります）'
        elif b.mode in ('boot', 'up', 'hold') and b.event({'do': 'sit'}):
            self.note = why + '（伏せて切ります）'
        elif not self.note:
            self.note = why

    def tick(self):
        t0 = time.perf_counter()
        rig, b = self.rig, self.brain
        pos, iq, age = rig.read()
        ok = np.isfinite(pos) & (age <= (AGE_ARMED if rig.armed else AGE_IDLE))
        reb = rig.reboots()
        if reb and self.off is not None:
            self.off, b.zero, b.cal_corr = None, np.zeros(12), None
            self.origin, self.k0, self.corr_seen, self.save, self.ses_saved = 'none', None, None, None, True
            if rig.armed:
                self.stop('基板が起動し直しました（ノード %s）' % reb)
            self.note = '基板が起動し直したので、原点を捨てました（ノード %s）' % reb
        if self.off is None:
            if not ok.all():
                self.note = '基板の位置を待っています（%d / 12）' % int(ok.sum())
                return self.done(t0)
            if self.k0 is None:
                self.k0 = self.k
            ses = self.from_session(pos)
            r = None if isinstance(ses, tuple) else self.from_ref(pos)
            if 'wait' in (ses, r) and (self.k - self.k0) * DT < REF_WAIT:
                self.note = '基板の起動の時刻・エンコーダの角度を待っています'
                return self.done(t0)
            if isinstance(ses, tuple):
                self.off, self.origin = ses
                self.ref_dev, self.ses_saved = None, True
            elif isinstance(r, tuple):
                self.off, self.ref_dev = r
                self.origin, self.ses_saved = 'ref', False
            else:
                self.off = LIE12 - SIGN * np.degrees(pos) / S.N
                self.origin, self.ref_dev = 'none', None
            if self.note.startswith('基板の'):
                self.note = ''
        use = np.isfinite(pos)
        self.q = np.where(use, SIGN * np.degrees(np.where(use, pos, 0.0)) / S.N + self.off, self.q)
        self.iq = SIGN * iq
        self.learn()
        if b.cal_corr is not None and b.cal_corr is not self.corr_seen:
            self.corr_seen, self.origin, self.ses_saved = b.cal_corr, 'cal', False
        if not self.ses_saved and self.origin != 'none' and b.mode == 'off':
            self.ses_saved = self.save_session()
        if self.save is not None and ok.all():
            self.save_step()
        if self.prep is not None:
            self.prep_step()
        if rig.armed:
            if not ok.all():
                self.stop('%sの返事が途切れました' % name_of(int(np.argmin(ok))))
            tr = rig.tripped()
            if any(x is True for x in tr):
                self.stop('%sの基板が遮断しました' % name_of(tr.index(True)))
            if b.mode in UPRIGHT and not self.sit_after and self.k % 20 == 0:
                th = rig.therm()
                hot = [i for i in range(12) if th[i] is not None and th[i] >= THERM_SIT]
                if hot:
                    self.stop('%sの基板の熱の見積もりが %d %% になりました' % (name_of(hot[0]), th[hot[0]]))
        elif not ok.all() and b.mode != 'cal':
            self.note = '%sの位置が読めません' % name_of(int(np.argmin(ok)))
            return self.done(t0)
        if self.cal_go_k is not None:
            if b.mode != 'cal' or b.cal is None or b.cal.phase != 'lift':
                self.cal_go_k = None
            elif (self.k - self.cal_go_k) * DT >= CAL_GO_WAIT:
                self.cal_go_k = None
                b.event({'do': 'calgo'})
        if self.sit_after and b.mode == 'hold':
            self.sit_after = False
            b.event({'do': 'sit'})
        want = self.want if b.mode == 'trot' and (self.k - self.want_k) * DT <= VEL_T else np.zeros(3)
        o = b.tick(dict(q=self.q, gyro=np.zeros(3), acc=np.array([0.0, 0.0, 9.81]), iq=self.iq, imu=rig.imu()), want)
        if b.mode not in ('off', 'cal') + STAND + WALK:
            self.drop('頭が思っていない状態になったので切りました')
            if rig.armed:
                rig.disarm()
            return self.done(t0)
        if o['on'] and not rig.armed:
            why = rig.arm()
            if why:
                self.drop('通電できません：' + ' ／ '.join(why[:3]) + (' ほか %d 件' % (len(why) - 3) if len(why) > 3 else ''))
            else:
                self.prev = None
            return self.done(t0)
        if rig.armed and not o['on']:
            rig.disarm()
            self.prev = None
            if b.why:
                self.note = b.why
            return self.done(t0)
        if rig.armed:
            tgt = np.asarray(o['tgt'], float)
            if self.prev is not None and np.abs(tgt - self.prev).max() > JUMP_DEG:
                i = int(np.argmax(np.abs(tgt - self.prev)))
                self.stop('%sの目標が 1 回で %.1f° 動いたので止めました' % (name_of(i), abs(tgt[i] - self.prev[i])))
                tgt = self.prev + np.clip(tgt - self.prev, -JUMP_DEG, JUMP_DEG)
            if b.mode in WALK and getattr(b, 'fb', None) is not None and (getattr(b, 'fb_what', None) in LAG_OFF or brain.FB_SET.get(getattr(b, 'fb_what', None), {}).get('kind') == 'dance_trot'):
                self.lag_n = 0
            elif b.mode in UPRIGHT:
                lag = np.abs(tgt - self.q)
                self.lag_n = self.lag_n + 1 if lag.max() > LAG_STAND else 0
                if self.lag_n > LAG_T / DT:
                    i = int(np.argmax(lag))
                    self.stop('%sが目標から %.0f° 遅れています（力が足りないか、何かに当たっている）' % (name_of(i), lag[i]))
                    self.lag_n = 0
            self.prev = tgt
            rig.interp = bool(o.get('interp'))
            rig.send(SIGN * np.radians(tgt - self.off) * S.N, SIGN * np.radians(o['tgtv']) * S.N, o['kp'], o['kd'], SIGN * np.asarray(o['ff'], float))
            if rig.dead:
                self.stop('CAN の口が外れました：%s' % sorted(rig.dead))
        return self.done(t0, o)

    def record(self, o):
        rig, b = self.rig, self.brain
        if rig.armed:
            if not self.rec_live:
                self.rec, self.rec_th, self.rec_live, self.rec_part = [], [], True, 0
                self.rec_what, self.rec_t0, self.rec_k0 = (b.mode if b.mode != 'boot' else 'stand'), time.time(), self.k
                self.rec_s0 = self.rec_t0
            self.rec_end = None
        elif self.rec_live and self.rec_end is None:
            self.rec_end = self.k + round(REC_TAIL / DT)
        if not self.rec_live:
            return
        if self.k % REC_EVERY == 0:
            ph = b.cal.phase if b.mode == 'cal' and b.cal is not None else ''
            tgt = self.q if o is None else np.asarray(o['tgt'], float)
            kp = 0.0 if o is None or not rig.armed else float(np.asarray(o['kp'], float)[0])
            now = time.time()
            self.rec.append(((self.k - self.rec_k0) * DT, b.mode + (':' + ph if ph else ''), (self.q + b.zero).astype(np.float32), (tgt + b.zero).astype(np.float32),
                             self.iq.astype(np.float32), kp, bool(rig.armed),
                             np.r_[b.cmd_now() if b.mode in WALK else np.zeros(3), b.gait.h, b.gait.dx].astype(np.float32),
                             np.full(6, np.nan, np.float32) if (im := rig.imu()) is None else np.asarray(im, np.float32), now,
                             np.full(16, np.nan, np.float32) if (fr := b.fb_row()) is None else np.asarray(fr, np.float32),
                             np.zeros(36, np.float32) if o is None or not rig.armed else np.r_[o['kp'], o['kd'], o['ff']].astype(np.float32)))
            if self.k % 20 == 0:
                vb = rig.vbat()
                self.rec_th.append(((self.k - self.rec_k0) * DT, [np.nan if x is None else float(x) for x in rig.therm()], np.nan if vb is None else float(vb), now))
            if len(self.rec) >= REC_MAX:
                self.rec_part += 1
                rows, th, meta = self.rec, self.rec_th, self.rec_meta(self.rec_part)
                self.rec, self.rec_th, self.rec_t0 = [], [], time.time()
                threading.Thread(target=self.rec_write, args=(rows, th, meta), daemon=False).start()
        if self.rec_end is not None and self.k >= self.rec_end:
            self.rec_save()

    def rec_meta(self, part):
        tag = '' if part == 0 else '_part%02d' % part
        return dict(name='%s_%s%s.npz' % (time.strftime('%Y%m%d_%H%M%S', time.localtime(self.rec_t0)), self.rec_what or 'run', tag),
                    note=self.note, why=self.brain.why or '', origin=self.origin, imax=[np.nan if x is None else x for x in self.rig.imax()],
                    therm=[np.nan if x is None else x for x in self.rig.therm()], session=self.rec_s0, part=part)

    def rec_save(self):
        rows, th = self.rec, self.rec_th
        self.rec, self.rec_th, self.rec_end, self.rec_live = [], [], None, False
        meta = self.rec_meta(self.rec_part + 1 if self.rec_part else 0)
        if rows:
            self.rec_write(rows, th, meta)

    def rec_write(self, rows, th, meta):
        try:
            os.makedirs(self.rec_dir, exist_ok=True)
            path = os.path.join(self.rec_dir, meta['name'])
            if os.path.exists(path):
                path = path[:-4] + '_%d.npz' % int(time.time() * 1000 % 1000)
            tmp = path + '.tmp'
            with open(tmp, 'wb') as f:
                np.savez_compressed(f, t=np.array([r[0] for r in rows]), mode=np.array([r[1] for r in rows]),
                                    wall=np.array([r[9] for r in rows]),
                                    q=np.array([r[2] for r in rows]), tgt=np.array([r[3] for r in rows]), iq=np.array([r[4] for r in rows]),
                                    kp=np.array([r[5] for r in rows], np.float32), armed=np.array([r[6] for r in rows]),
                                    walk=np.array([r[7] for r in rows], np.float32).reshape(-1, 5),
                                    fb=np.array([r[10] for r in rows], np.float32).reshape(-1, 16),
                                    ctl=np.array([r[11] for r in rows], np.float32).reshape(-1, 36),
                                    imu=np.array([r[8] for r in rows], np.float32).reshape(-1, 6),
                                    note=np.array(meta['note']), why=np.array(meta['why']), origin=np.array(meta['origin']), node=np.array(NODE), sign=SIGN,
                                    imax=np.array(meta['imax']), session=np.array(meta['session']), part=np.array(meta['part']),
                                    therm_t=np.array([x[0] for x in th]), therm_log=np.array([x[1] for x in th], np.float32).reshape(-1, 12),
                                    vbat_log=np.array([x[2] for x in th], np.float32),
                                    therm_wall=np.array([x[3] for x in th]),
                                    therm=np.array(meta['therm']))
            os.replace(tmp, path)
            self.rec_last = os.path.basename(path)
        except (OSError, ValueError) as x:
            self.rec_last = '書けませんでした：%s' % x

    def done(self, t0, o=None):
        self.record(o)
        self.us += ((time.perf_counter() - t0) * 1e6 - self.us) * 0.05
        self.k += 1

    def state(self):
        rig, st = self.rig, self.brain.status()
        can = dict(st['can'])
        can.update(stand=self.off is not None and self.origin != 'none' and not rig.armed and st['mode'] == 'off' and self.save is None and self.prep is None,
                   trot=bool(st['can'].get('trot')) and bool(rig.armed) and not self.sit_after, stop=bool(st['can'].get('stop')),
                   trot1=bool(st['can'].get('trot1')) and bool(rig.armed) and not self.sit_after, trot2=bool(st['can'].get('trot2')) and bool(rig.armed) and not self.sit_after,
                   trot3=bool(st['can'].get('trot3')) and bool(rig.armed) and not self.sit_after,
                   trot4=bool(st['can'].get('trot4')) and bool(rig.armed) and not self.sit_after,
                   trot5=bool(st['can'].get('trot5')) and bool(rig.armed) and not self.sit_after,
                   trot6=bool(st['can'].get('trot6')) and bool(rig.armed) and not self.sit_after,
                   trot7=bool(st['can'].get('trot7')) and bool(rig.armed) and not self.sit_after,
                   trot8=bool(st['can'].get('trot8')) and bool(rig.armed) and not self.sit_after,
                   trot9=bool(st['can'].get('trot9')) and bool(rig.armed) and not self.sit_after,
                   trot10=bool(st['can'].get('trot10')) and bool(rig.armed) and not self.sit_after,
                   trot11=bool(st['can'].get('trot11')) and bool(rig.armed) and not self.sit_after,
                   trot12=bool(st['can'].get('trot12')) and bool(rig.armed) and not self.sit_after,
                   trot13=bool(st['can'].get('trot13')) and bool(rig.armed) and not self.sit_after,
                   trot14=bool(st['can'].get('trot14')) and bool(rig.armed) and not self.sit_after,
                   trot15=bool(st['can'].get('trot15')) and bool(rig.armed) and not self.sit_after,
                   trot16=bool(st['can'].get('trot16')) and bool(rig.armed) and not self.sit_after,
                   trot17=bool(st['can'].get('trot17')) and bool(rig.armed) and not self.sit_after,
                   trot18=bool(st['can'].get('trot18')) and bool(rig.armed) and not self.sit_after,
                   trot19=bool(st['can'].get('trot19')) and bool(rig.armed) and not self.sit_after,
                   trot20=bool(st['can'].get('trot20')) and bool(rig.armed) and not self.sit_after,
                   trot21=bool(st['can'].get('trot21')) and bool(rig.armed) and not self.sit_after,
                   trot22=bool(st['can'].get('trot22')) and bool(rig.armed) and not self.sit_after,
                   trot23=bool(st['can'].get('trot23')) and bool(rig.armed) and not self.sit_after,
                   trot24=bool(st['can'].get('trot24')) and bool(rig.armed) and not self.sit_after,
                   trot25=bool(st['can'].get('trot25')) and bool(rig.armed) and not self.sit_after,
                   trot26=bool(st['can'].get('trot26')) and bool(rig.armed) and not self.sit_after,
                   trot27=bool(st['can'].get('trot27')) and bool(rig.armed) and not self.sit_after,
                   trot28=bool(st['can'].get('trot28')) and bool(rig.armed) and not self.sit_after,
                   mpctrot=MPCTROT_HW and bool(st['can'].get('mpctrot')) and bool(rig.armed) and not self.sit_after,
                   comcal=bool(st['can'].get('comcal')) and bool(rig.armed) and not self.sit_after,
                   comcalb=COMCALB_HW and bool(st['can'].get('comcalb')) and bool(rig.armed) and not self.sit_after,
                   diag=bool(st['can'].get('diag')) and bool(rig.armed) and not self.sit_after,
                   guard=bool(st['can'].get('guard')) and bool(rig.armed) and not self.sit_after,
                   trotx2=bool(st['can'].get('trotx2')) and bool(rig.armed) and not self.sit_after,
                   comcalx2=bool(st['can'].get('comcalx2')) and bool(rig.armed) and not self.sit_after,
                   sit=bool(st['can'].get('sit')) or (st['mode'] in WALK and not self.sit_after),
                   push=False, home=False, estop=True, clear=not rig.armed,
                   saveref=self.off is not None and self.origin == 'cal' and not rig.armed and st['mode'] == 'off' and self.save is None)
        for k in list(can):
            if is_dance(k):
                can[k] = bool(can[k]) and bool(rig.armed) and not self.sit_after
        if self.off is None:
            can['cal'] = False
        calp = st.get('calp', '')
        if self.cal_go_k is not None:
            can.update(calgo=False, calstop=True)
            calp = 'wait'
            st = dict(st, s='キャリブレーション：あと %d 秒で始めます（脚に触れないでください）' % max(1, int(np.ceil(CAL_GO_WAIT - (self.k - self.cal_go_k) * DT))))
        tr = rig.tripped()
        vb = rig.vbat()
        return dict(q=np.round(self.q + self.brain.zero, 2).tolist(), iq=np.round(np.abs(self.iq), 1).tolist(), mode=st['mode'], s=st['s'], why=st.get('why') or '',
                    cal=st.get('cal'), calp=calp, can=can, rise=st.get('rise', ''), cmd=st.get('cmd', [0, 0, 0]), pose=st.get('pose'), cc=st.get('cc'),
                    hw=dict(alive=rig.alive(), trip=[None if x is None else bool(x) for x in tr], armed=bool(rig.armed), tx=int(rig.tx),
                            buses=rig.layout(), note=self.note, notes=self.notes, us=round(self.us), ready=self.off is not None,
                            listen_only=bool(rig.listen_only), sim=isinstance(rig, SimRig),
                            origin=self.origin, ref=None if not self.ref else dict(when=self.ref.get('when'), dev=None if self.ref_dev is None else round(self.ref_dev, 1)),
                            ref_note=self.ref_note, es=sum(x is not None for x in self.es), ver=VER,
                            imu=None if (im := rig.imu()) is None else np.round(im, 3).tolist(),
                            therm=max([x for x in rig.therm() if x is not None], default=None), rec=self.rec_last,
                            vbat=None if vb is None else round(float(vb), 2), cells=BAT_CELLS, vwarn=BAT_WARN,
                            vlow=bool(vb is not None and vb / BAT_CELLS < BAT_WARN),
                            unchecked=[calib.LEG_JA[k] for k, l in enumerate(S.LEGS) if not CFG['sign_checked'].get(l)]))


def serve(core, port=PORT, idle_exit=IDLE_EXIT):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', port))
    srv.listen(1)
    srv.setblocking(False)
    print('待っています', port, core.rig.layout(), core.notes, flush=True)
    cli, buf, heard, alone = None, b'', 0.0, time.time()
    t_next = time.time()
    while True:
        t_next += DT
        now = time.time()
        if now - t_next > 0.1:
            t_next = now + DT
        if cli is None:
            try:
                cli, addr = srv.accept()
                cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                cli.setblocking(False)
                buf, heard = b'', now
                print('つながった', addr, flush=True)
            except (BlockingIOError, OSError):
                if not core.rig.armed and now - alone > idle_exit:
                    print('だれもつながらないので終わります', flush=True)
                    break
        else:
            gone = False
            try:
                while True:
                    x = cli.recv(4096)
                    if not x:
                        gone = True
                        break
                    buf += x
                    heard = now
            except BlockingIOError:
                pass
            except OSError:
                gone = True
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if 'do' in e:
                    ok = core.event(e)
                    print('押した', e['do'], '→', ok, core.note, flush=True)
                elif 'vel' in e:
                    core.vel(e['vel'])
                elif 'pose' in e:
                    print('姿勢', e['pose'], '→', core.pose(e['pose']), flush=True)
                elif 'gff' in e:
                    print('重力の補償', e['gff'], '→', core.gff(e['gff']), flush=True)
                elif 'soft' in e:
                    print('足上げの形', e['soft'], '→', core.soft(e['soft']), flush=True)
                elif 'gset' in e:
                    print('歩き方の値', e['gset'], '→', core.gset(e['gset']), flush=True)
                elif 'kp' in e:
                    print('Kp', e['kp'], '→', core.kp(e['kp']), flush=True)
            if gone or now - heard > LINK_LOST:
                print('切れた', flush=True)
                try:
                    cli.close()
                except OSError:
                    pass
                cli, alone = None, now
                core.lost()
        try:
            core.tick()
        except Exception:
            import traceback
            traceback.print_exc()
            try:
                core.note = (core.note + '・' if core.note else '') + '受け口の中でエラーが出て止まりました'
                core.rec_save()
            except Exception:
                traceback.print_exc()
            raise
        if cli is not None and core.k % 6 == 0:
            try:
                cli.sendall((json.dumps(core.state(), ensure_ascii=False, separators=(',', ':')) + '\n').encode())
            except (BlockingIOError, OSError):
                pass
        core.rig.wait(t_next)
    core.brain.solver.close()
    if getattr(core.brain, 'mit_solver', None) is not None:
        core.brain.mit_solver.close()


def scan_print():
    rig = KrcRig(listen_only=True)
    notes = rig.scan(listen=1.5)
    end = time.time() + 6.0
    while time.time() < end:
        rig.wait(time.time() + 0.05)
    pos, _iq, age = rig.read()
    al = rig.alive()
    print(json.dumps(dict(buses=rig.layout(), notes=notes, tx=rig.tx, alive=al,
                          pos_rad=[None if not np.isfinite(x) else round(float(x), 4) for x in pos],
                          age_s=[None if not np.isfinite(x) else round(float(x), 3) for x in age],
                          scale=[rig.bus_of[n].scale_of(n)[0] if n in rig.bus_of else None for n in NODE],
                          cal=[rig.bus_of[n].cal_of(n) if n in rig.bus_of else None for n in NODE],
                          mode_why=[rig.bus_of[n].board_mode_why(n, final=False) if n in rig.bus_of else None for n in NODE],
                          prm={k: [None if n not in rig.bus_of or rig.bus_of[n].param_reported(n, pid) is None else rig.bus_of[n].param_reported(n, pid)[0] for n in NODE]
                               for pid, k in ((1, 'imax_A'), (7, 'timeout_ms'), (37, 'lost_hold_ms'), (38, 'lost_rel_ms'))},
                          uptime_s=[rig.bus_of[n].axes[n].uptime_s if n in rig.bus_of else None for n in NODE], vbat=rig.vbat(),
                          enc=rig.enc_pairs()[1], count=rig.enc_pairs()[0], dir=rig.enc_dir(), now=time.time(), boots=rig.boots(),
                          arm_why=rig.arm_why(ask=True)), ensure_ascii=False))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == 'scan':
        scan_print()
    else:
        port = int(a[a.index('--port') + 1]) if '--port' in a else PORT
        rig = SimRig() if '--sim' in a else KrcRig(listen_only='--listen-only' in a)
        if '--sim' not in a:
            brain.CC_DEFAULT = dict(dx=-22.8, sy=-7.7, n=57, ok=True, halt=False, at='2026-12-24 19:32:14')
            brain.CC_ROLL0 = -1.01
        if '--sim' in a:
            import tempfile
            serve(Core(rig, os.path.join(tempfile.mkdtemp(), 'startup_ref.json')), port)
        else:
            serve(Core(rig, REF_PATH, SES_PATH), port)
