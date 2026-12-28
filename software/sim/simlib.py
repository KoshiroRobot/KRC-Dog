import json
import math
import os

try:
    import mujoco
except ImportError:
    mujoco = None
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
XML = os.path.join(OUT, 'krc_dog.xml')
INFO = json.load(open(os.path.join(OUT, 'model_info.json')))
LEGS = ['FR', 'FL', 'BL', 'BR']
JN = [f'{l}_{j}' for l in LEGS for j in ('body', 'hip', 'tin')]
N, ETA, KT_FW = 9.0, 0.9, 0.30
KT = np.array([0.2994, 0.3065, 0.2967] * 4)
I_MAX = 7.4
ETA_HI = None
R_PH, L_PH, PP, VMAX = 1.68, 0.75e-3, 21, 25.2 * 0.90 / math.sqrt(3.0)
KE = KT / 1.5
L1, L7, D_OFF = 0.25, 0.25, 0.12975
LIM = dict(body=(-48, 48), hip=(-110, 30), tout=(48, 156))
H = {l: np.array(INFO['H'][l]) for l in LEGS}
SIDE = {l: (-1 if l[1] == 'R' else 1) for l in LEGS}
R_FOOT = 0.0225

_tab = np.array(json.load(open(os.path.join(HERE, '..', 'opt', 'knee_table.json'), encoding='utf-8'))['rows'], float)
_tab = _tab[np.argsort(_tab[:, 0])]


def tin_of(tout):
    return np.interp(tout, _tab[:, 0], _tab[:, 1])


def tout_of(tin):
    return np.interp(tin, _tab[:, 1], _tab[:, 0])


def fk(l, body, hip, tout):
    b, q, t = map(math.radians, (body, hip, tout))
    xp = L1 * math.sin(q) + L7 * math.sin(q + t)
    zp = -L1 * math.cos(q) - L7 * math.cos(q + t)
    y = -D_OFF * math.cos(b) - zp * math.sin(b)
    z = -D_OFF * math.sin(b) + zp * math.cos(b)
    return np.array([xp, -SIDE[l] * y, z])


class Unreachable(Exception):
    pass


def ik(l, p, check=True):
    px, py, pz = p[0], -SIDE[l] * p[1], p[2]
    s2 = py * py + pz * pz - D_OFF ** 2
    if s2 < 0:
        raise Unreachable(f'{l}: 足先が股の面より内側')
    zp = -math.sqrt(s2)
    b = math.atan2(pz, py) - math.atan2(zp, -D_OFF)
    c = (px * px + zp * zp - L1 ** 2 - L7 ** 2) / (2 * L1 * L7)
    if not -1 <= c <= 1:
        raise Unreachable(f'{l}: 届かない（面の中で {math.hypot(px, zp) * 1000:.0f} mm）')
    t = math.acos(c)
    q = math.atan2(px, -zp) - math.atan2(L7 * math.sin(t), L1 + L7 * math.cos(t))
    w = lambda a: (math.degrees(a) + 180) % 360 - 180
    body, hip, tout = w(b), w(q), math.degrees(t)
    if check:
        for n, x in (('body', body), ('hip', hip), ('tout', tout)):
            lo, hi = LIM[n]
            if not lo - 4 <= x <= hi + 4:
                raise Unreachable(f'{l}: {n} {x:.1f}° が範囲 {lo}〜{hi} の外')
    tout = min(max(tout, LIM['tout'][0]), LIM['tout'][1])
    return body, hip, float(tin_of(tout)), tout


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def body_ik(pos, rot, feet):
    out = []
    for l in LEGS:
        out += list(ik(l, rot.T @ (feet[l] - pos) - H[l])[:3])
    return np.array(out)


class Dog:
    def __init__(self, kp=12.0, kd=0.15, mu_foot=0.8, mu_body=0.35, model=None):
        self.m = model or mujoco.MjModel.from_xml_path(XML)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.kp, self.kd = np.full(12, kp), np.full(12, kd)
        self.qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in JN])
        self.va = np.array([m.jnt_dofadr[m.joint(n).id] for n in JN])
        self.foot_g = {l: m.geom(f'{l}_foot').id for l in LEGS}
        self.floor = m.geom('floor').id
        for g in range(m.ngeom):
            if g in self.foot_g.values():
                m.geom_friction[g, 0] = mu_foot
            else:
                m.geom_friction[g, 0] = mu_body
        m.geom_friction[self.floor, 0] = mu_body
        self.iq = np.zeros(12)
        self.tgt = np.zeros(12)
        self.tgtv = np.zeros(12)
        self.ff = np.zeros(12)
        self.on = np.ones(12, bool)
        self.ext = None
        a, b = m.sensor('gyro').adr[0], m.sensor('acc').adr[0]
        self.imu_adr = np.r_[a:a + 3, b:b + 3]
        self.imu_sum, self.imu_n = np.zeros(6), 0
        self.iq_sum = np.zeros(12)
        self.reset()

    def q_deg(self):
        return np.degrees(self.d.qpos[self.qa])

    def reset(self, z=None):
        mujoco.mj_resetData(self.m, self.d)
        if z is not None:
            self.d.qpos[2] = z
        mujoco.mj_forward(self.m, self.d)
        self.tgt = self.q_deg()
        self.tgtv[:] = 0

    def set_pose(self, deg12, base_z):
        mujoco.mj_resetData(self.m, self.d)
        d, m = self.d, self.m
        d.qpos[2] = base_z
        d.qpos[self.qa] = np.radians(deg12)
        for i, l in enumerate(LEGS):
            tin = deg12[i * 3 + 2]
            tout = float(tout_of(tin))
            d.qpos[m.jnt_qposadr[m.joint(f'{l}_knee').id]] = math.radians(tout)
            self._close(l)
        mujoco.mj_forward(m, d)
        self.tgt = self.q_deg()
        self.tgtv[:] = 0

    def _close(self, l):
        m, d = self.m, self.d
        a = m.jnt_qposadr[m.joint(f'{l}_rodj').id]
        eid = m.equality(f'{l}_E').id
        b1, b2 = m.eq_obj1id[eid], m.eq_obj2id[eid]
        p1, p2 = m.eq_data[eid, 0:3], m.eq_data[eid, 3:6]

        def err(x):
            d.qpos[a] = x
            mujoco.mj_kinematics(m, d)
            e = (d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ p1) - (d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ p2)
            return float(np.linalg.norm(e))
        xs = np.linspace(-math.pi, math.pi, 721)
        x = xs[int(np.argmin([err(x) for x in xs]))]
        s = 0.01
        for _ in range(40):
            c = [(err(x + k * s), x + k * s) for k in (-1, 0, 1)]
            e, x = min(c)
            s *= 0.6
        err(x)

    def _rod_err(self, l, x):
        m, d = self.m, self.d
        d.qpos[m.jnt_qposadr[m.joint(f'{l}_rodj').id]] = x
        mujoco.mj_kinematics(m, d)
        eid = m.equality(f'{l}_E').id
        b1, b2 = m.eq_obj1id[eid], m.eq_obj2id[eid]
        e = (d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[eid, 0:3]) - (d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ m.eq_data[eid, 3:6])
        return float(np.linalg.norm(e))

    def show(self, deg12):
        m, d = self.m, self.d
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qvel[:] = 0
        d.qpos[self.qa] = np.radians(deg12)
        for i, l in enumerate(LEGS):
            d.qpos[m.jnt_qposadr[m.joint(f'{l}_knee').id]] = math.radians(float(tout_of(deg12[i * 3 + 2])))
            a = m.jnt_qposadr[m.joint(f'{l}_rodj').id]
            x, s = float(d.qpos[a]), 0.05
            e = self._rod_err(l, x)
            for _ in range(14):
                c = min((self._rod_err(l, x + k * s), x + k * s) for k in (-1, 1))
                if c[0] < e:
                    e, x = c
                else:
                    s *= 0.5
            if e > 0.002:
                self._close(l)
            else:
                d.qpos[a] = x
        mujoco.mj_kinematics(m, d)
        low = min([float(d.site(f'{l}_foot').xpos[2]) - R_FOOT for l in LEGS] + [float(d.xpos[m.body(f'{l}_shank').id][2]) - 0.025 for l in LEGS])
        d.qpos[2] = max(0.068, -low)
        mujoco.mj_kinematics(m, d)

    def motor(self):
        d = self.d
        th, om = d.qpos[self.qa], d.qvel[self.va]
        tgt, tgtv = self.tgt, self.tgtv
        if self.ext is not None:
            a, t, tm = self.ext
            tgt, tgtv = tgt + tgtv * t + 0.5 * a * t * t, tgtv + a * t
            self.ext[1] = min(t + self.m.opt.timestep, tm)
        tau = self.kp * N * (np.radians(tgt) - th) + self.kd * N * (np.radians(tgtv) - om) + self.ff
        iq = np.clip(tau / KT_FW, -I_MAX, I_MAX)
        wm = om * N
        a = R_PH ** 2 + (PP * wm * L_PH) ** 2
        ke = KE * np.abs(wm)
        disc = (R_PH * ke) ** 2 - a * (ke ** 2 - VMAX ** 2)
        imax = np.where(disc > 0, (-R_PH * ke + np.sqrt(np.maximum(disc, 0))) / a, 0.0)
        drive = iq * wm > 0
        iq = np.where(drive, np.sign(iq) * np.minimum(np.abs(iq), np.maximum(imax, 0)), iq)
        iq = np.where(self.on, iq, 0.0)
        self.iq = iq
        t = KT * iq * N
        s = np.tanh(t * om / 0.3)
        eta = ETA if ETA_HI is None else ETA + (ETA_HI - ETA) * np.clip(np.abs(iq) / I_MAX, 0.0, 1.0)
        d.ctrl[:] = t * eta ** s

    def step(self, n=1):
        for _ in range(n):
            self.motor()
            mujoco.mj_step(self.m, self.d)
            self.imu_sum += self.d.sensordata[self.imu_adr]
            self.iq_sum += self.iq
            self.imu_n += 1

    def contacts(self):
        f = np.zeros(6)
        feet = {l: 0.0 for l in LEGS}
        other = {}
        selfhit = {}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            mujoco.mj_contactForce(self.m, self.d, i, f)
            if f[0] <= 0:
                continue
            g = [c.geom1, c.geom2]
            if self.floor in g:
                o = g[0] if g[1] == self.floor else g[1]
                for l in LEGS:
                    if o == self.foot_g[l]:
                        feet[l] += f[0]
                        break
                else:
                    nm = self.m.body(self.m.geom_bodyid[o]).name
                    other[nm] = other.get(nm, 0) + f[0]
            else:
                nm = ' x '.join(sorted(self.m.geom(x).name for x in g))
                selfhit[nm] = max(selfhit.get(nm, 0), f[0])
        return feet, other, selfhit

    def tilt(self):
        R = self.d.body('base').xmat.reshape(3, 3)
        return math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(-math.asin(np.clip(R[2, 0], -1, 1))), math.degrees(math.atan2(R[1, 0], R[0, 0]))

    def foot_w(self, l):
        return self.d.site(f'{l}_foot').xpos.copy()

    def com(self):
        return self.d.subtree_com[self.m.body('base').id].copy()


class Sensors:
    GYRO_SD = math.radians(0.5)
    GYRO_BIAS = math.radians(3.0)
    GYRO_WALK = math.radians(0.01)
    ACC_SD = 0.2
    ACC_BIAS = 0.05
    MOUNT = math.radians(0.3)
    ENC_SD = math.radians(0.05)
    IQ_SD = 0.05
    DELAY = 1

    def __init__(self, dog, dt=0.005, seed=0, zero=None):
        self.dog, self.dt = dog, dt
        self.zero = np.zeros(12) if zero is None else np.asarray(zero, float)
        self.rng = rng = np.random.default_rng(seed)
        self.rng_iq = np.random.default_rng(seed + 7919)
        self.bg = rng.normal(0, self.GYRO_BIAS, 3)
        self.ba = rng.normal(0, self.ACC_BIAS, 3)
        a = rng.normal(0, self.MOUNT, 2)
        self.Rm = rpy(a[0], a[1], 0).T
        self.buf = []

    def read(self):
        d, rng = self.dog, self.rng
        if d.imu_n:
            imu, iq = d.imu_sum / d.imu_n, d.iq_sum / d.imu_n
        else:
            imu, iq = d.d.sensordata[d.imu_adr].copy(), d.iq.copy()
        d.imu_sum[:], d.imu_n = 0, 0
        d.iq_sum[:] = 0
        self.bg += rng.normal(0, self.GYRO_WALK * math.sqrt(self.dt), 3)
        s = dict(q=np.degrees(d.d.qpos[d.qa] + rng.normal(0, self.ENC_SD, 12)) + self.zero,
                 gyro=self.Rm @ imu[:3] + self.bg + rng.normal(0, self.GYRO_SD, 3),
                 acc=self.Rm @ imu[3:] + self.ba + rng.normal(0, self.ACC_SD, 3),
                 iq=iq + self.rng_iq.normal(0, self.IQ_SD, 12))
        self.buf.append(s)
        if len(self.buf) > self.DELAY + 1:
            self.buf.pop(0)
        return self.buf[0]


class Hoist:
    Z_UP, KP, KD, KR, KDR, SETTLE = 0.65, 4000.0, 400.0, 400.0, 40.0, 0.6

    def __init__(self, dog):
        self.dog, self.b = dog, dog.m.body('base').id
        self.mass = float(dog.m.body_subtreemass[self.b])
        self.on, self.lower, self.t, self.T = False, False, 0.0, 1.0
        self.xy, self.yaw, self.z0, self.z1 = np.zeros(2), 0.0, 0.0, 0.0

    def up(self, T=1.5):
        d = self.dog.d
        self.xy, self.yaw = d.qpos[:2].copy(), math.radians(self.dog.tilt()[2])
        self.z0, self.z1, self.t, self.T, self.on, self.lower = float(d.qpos[2]), self.Z_UP, 0.0, T, True, False

    def down(self, T=2.0):
        if self.on and not self.lower:
            self.z0, self.z1, self.t, self.T, self.lower = self.z_now(), 0.05, 0.0, T, True

    def z_now(self):
        return self.z0 + (self.z1 - self.z0) * float(minjerk(self.t / self.T))

    def ready(self):
        return self.on and not self.lower and self.t >= self.T + self.SETTLE

    def wrench(self, dt):
        if not self.on:
            return np.zeros(6)
        self.t += dt
        d = self.dog.d
        f = self.KP * (np.r_[self.xy, self.z_now()] - d.qpos[:3]) - self.KD * d.qvel[:3]
        f[2] = min(max(f[2] + self.mass * 9.81, 0.0), 3 * self.mass * 9.81)
        R = d.xmat[self.b].reshape(3, 3)
        Rd = rpy(0, 0, self.yaw)
        e = 0.5 * sum(np.cross(R[:, k], Rd[:, k]) for k in range(3))
        tq = self.KR * e - self.KDR * (R @ d.qvel[3:6])
        if self.lower and (self.t >= self.T or (self.t > 0.3 and f[2] < 0.05 * self.mass * 9.81)):
            self.on = False
            return np.zeros(6)
        return np.r_[f, tq]


def minjerk(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


class Rec:
    def __init__(self, dog, every=20):
        self.dog, self.every, self.k = dog, every, 0
        self.rows, self.qpos = [], []
        self.selfhit = {}

    def tick(self):
        dog = self.dog
        if self.k % self.every == 0:
            feet, other, sh = dog.contacts()
            for k, v in sh.items():
                self.selfhit[k] = max(self.selfhit.get(k, 0), v)
            r = dict(t=dog.d.time, iq=dog.iq.copy(), q=dog.q_deg(), tgt=dog.tgt.copy(), z=float(dog.d.qpos[2]), rpy=dog.tilt(),
                     feet=[feet[l] for l in LEGS], other=sum(other.values()), other_by=other, com=dog.com())
            self.rows.append(r)
            self.qpos.append(dog.d.qpos.copy())
        self.k += 1

    def arr(self, k):
        return np.array([r[k] for r in self.rows])
