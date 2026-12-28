import time
import json
import os

import numpy as np

import balance as B
import calib
import gait as G
import mpc as M
import simlib as S
import standup

DT = 0.005
BOOT_MOVE, BOOT_T = 0.6, 1.0
DOWN_CUT = 1.5
FALL_DEG = 45.0
LABEL = {'off': '起動時姿勢（電源オフ）', 'boot': '電源を入れています', 'hold': '基準姿勢で立っています', 'cal': 'キャリブレーション', 'down': '伏せています',
         'trot': 'トロット', 'tstop': 'トロットを止めています', 'fall': '転びました', 'recover': '踏み出して立て直しています'}
WALKING = ('hold', 'recover', 'trot', 'tstop')
TROT_DX = {'trot1': G.DX0, 'trot2': -0.060, 'trot3': -0.060, 'trot4': -0.060, 'trot5': -0.060, 'trot6': -0.060, 'trot7': -0.060, 'trot8': -0.060, 'trot9': -0.060, 'trot10': -0.060, 'trot11': -0.060, 'trot12': -0.060, 'trot13': -0.060, 'trot14': -0.060, 'trot15': -0.035, 'trot16': -0.030, 'trot17': -0.060, 'trot18': -0.030, 'trot19': -0.030, 'trot20': -0.015, 'trot21': -0.015, 'trot22': -0.015, 'trot23': -0.015, 'trot24': -0.015, 'trot25': -0.015, 'trot26': -0.015}
TROT_SY = {'trot1': 0.0, 'trot2': 0.0, 'trot3': -0.005, 'trot4': 0.010, 'trot5': -0.010, 'trot6': -0.020, 'trot7': -0.015, 'trot8': -0.015, 'trot9': -0.015, 'trot10': -0.015, 'trot11': -0.015, 'trot12': -0.015, 'trot13': -0.015, 'trot14': -0.015, 'trot15': 0.0, 'trot16': 0.0, 'trot17': 0.0, 'trot18': 0.0, 'trot19': 0.0, 'trot20': 0.0, 'trot21': 0.0, 'trot22': 0.0, 'trot23': 0.0, 'trot24': 0.0, 'trot25': 0.0, 'trot26': 0.0}
TROT_GFF = {'trot8': 0.5, 'trot9': 0.5, 'trot10': 0.5, 'trot11': 0.5, 'trot12': 0.5, 'trot13': 0.5, 'trot14': 0.5, 'trot15': 0.5, 'trot16': 0.5, 'trot17': 0.5, 'trot18': 0.5, 'trot19': 0.5, 'trot20': 0.5, 'trot21': 0.5, 'trot22': 0.5, 'trot23': 0.5, 'trot24': 0.5, 'trot25': 0.5, 'trot26': 0.5}
TROT_T0, TROT_LIFT0, TROT_DUTY0 = 0.6, 0.04, 0.6
TROT_T = {'trot9': 0.3, 'trot10': 0.4, 'trot11': 0.5, 'trot12': 0.545, 'trot13': 1 / 3, 'trot14': 1 / 3, 'trot15': 1 / 3, 'trot16': 1 / 3, 'trot17': 0.30, 'trot18': 0.6, 'trot19': 1.0, 'trot20': 1.0, 'trot21': 1.0, 'trot22': 0.8, 'trot23': 1.0, 'trot24': 0.5, 'trot25': 0.30, 'trot26': 1.0}
TROT_LIFT = {'trot9': 0.02, 'trot10': 0.03, 'trot11': 0.04, 'trot12': 0.04, 'trot13': 0.025, 'trot14': 0.030, 'trot15': 0.025, 'trot16': 0.025, 'trot17': 0.025, 'trot18': 0.040, 'trot19': 0.100, 'trot20': 0.100, 'trot21': 0.100, 'trot22': 0.080, 'trot23': 0.100, 'trot24': 0.055, 'trot25': 0.025, 'trot26': 0.065}
TROT_SET = {'trot15': dict(h=0.400, dy=0.065, dyf=-0.065, duty=0.56, soft=(0.30, 0.008), lift_n=2.0, lean=(0.045, 0.030, 0.08, 0.30)),
            'trot20': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot21': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot22': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot23': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot26': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.7, soft=None, lift_n=1.0, lean=None, sx=0.75),
            'trot25': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot24': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot19': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot18': dict(h=0.400, dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None),
            'trot17': dict(h=0.400, dy=0.085, dyf=-0.085, duty=0.56, soft=(0.30, 0.008), lift_n=2.0, lean=(0.065, 0.030, 0.08, 0.30), back=(0.012, 0.05), sag_step=0.070),
            'trot16': dict(h=0.400, dy=0.085, dyf=-0.085, duty=0.56, soft=(0.30, 0.008), lift_n=2.0, lean=(0.045, 0.030, 0.08, 0.30))}
SET_IN_V = 0.15
GFF_STEP = 0.05
GFF_ON = 0.5
KP_ON = 0.5
TROT_KP = {'trot22': 30.0, 'trot23': 30.0, 'trot24': 30.0, 'trot25': 30.0, 'trot26': 30.0}
TROT_HWV = {'trot23': dict(fwd=0.38, back=0.38, side=0.22, turn=0.79), 'trot24': dict(fwd=0.30, back=0.30, side=0.11, turn=0.43), 'trot25': dict(fwd=0.38, back=0.38, side=0.22, turn=0.79), 'trot26': dict(fwd=0.26, back=0.23, side=0.12, turn=0.45)}
KP_LIM = (5.0, 60.0)
LIFT_LIM = (0.015, 0.035)
SPD_LIM = (0.5, 1.5)
TROT_SAG = {'trot15': 0.6, 'trot16': 0.6, 'trot17': 0.8}
LEG_K = 8000.0
SAG_STEP = 0.025
SAG_C = (-0.030, -0.005)
SAG_ON = 0.6


RR = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
FB_TILT_OFF = 20.0
FB_OFF, FB_BLEND, FB_TILT = 0.3, 0.2, 40.0
DIAG_KP_SW = 2.0
FB_KP_TAU = 0.02
IMU_CAL_N, IMU_STILL = 200, 0.03
HERE = os.path.dirname(os.path.abspath(__file__))
FB_SET = {}
try:
    import gait_fb as GF
    import gait_walk as GW
    _p = dict(GF.DEFAULT, **json.load(open(os.path.join(HERE, 'gait_fb_params.json'), encoding='utf-8'))['P'])
    FB_SET['trot27'] = dict(kind='trot', P=_p, name='トロット V27（フィードバック）', kp=_p['kp_st'], hwv=dict(fwd=0.30, back=0.15, side=0.12, turn=0.40))
    _p = GW.load('B')
    FB_SET['trot28'] = dict(kind='walk', P=_p, name='ウォーク V28（ラテラルシーケンス）', kp=_p['kp'], hwv=dict(fwd=0.25, back=0.10, side=0.08, turn=0.30))
except (ImportError, OSError, KeyError, ValueError):
    FB_SET = {}
try:
    import comcal as CC
    _p = dict(CC.DEFAULT)
    if 'trot27' in FB_SET:
        _v = FB_SET['trot27']['P']
        _p.update(kp=float(_v['kp_st']), kd=float(_v['kd_st']), gff=float(_v['gff']), kp_sw=float(_v['kp_sw']), kd_sw=float(_v['kd_sw']), g_tau=float(_v['g_tau']))
    FB_SET['comcal'] = dict(kind='comcal', P=_p, name='重心キャリブレーション', kp=_p['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
    _q = dict(_p, **({k: float(FB_SET['trot27']['P'][k]) for k in ('dx', 'sy')} if 'trot27' in FB_SET else {}))
    _q['kp_sw'] = DIAG_KP_SW
    FB_SET['diag'] = dict(kind='diag', P=_q, name='対角で立つ（確かめ用）', kp=_q['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except ImportError:
    CC = None
try:
    X2_LIFT = 0.040
    if 'trot27' in FB_SET:
        _v = FB_SET['trot27']
        _p = dict(_v['P'], T=float(_v['P']['T']) / 2, lift=X2_LIFT, k_v=0.20)
        FB_SET['trotx2'] = dict(kind='trot', P=_p, name='倍速トロット', kp=_p['kp_st'], hwv=dict(_v['hwv']))
    if 'comcal' in FB_SET:
        _c = FB_SET['comcal']['P']
        _p = dict(_c, lift=X2_LIFT, t_un=_c['t_un'] / 2, t_up=_c['t_up'] / 2, t_hold=_c['t_hold'] / 2, t_dn=_c['t_dn'] / 2)
        FB_SET['comcalx2'] = dict(kind='comcal', P=_p, name='倍速重心キャリブレーション', kp=_p['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except (KeyError, ValueError, TypeError):
    pass
try:
    import gait_mit as GM
    _p = dict(GM.DEFAULT, lift=0.052, **GM.UNITREE_SW)
    _pr = M.load_props()
    _p.update(dx=float(_pr['c'][0]), sy=float(_pr['c'][1]))
    FB_SET['mpctrot'] = dict(kind='mit', P=_p, name='主流のトロット（MIT の Convex MPC）', kp=12.0, hwv=dict(fwd=0.30, back=0.15, side=0.12, turn=0.40))
except (ImportError, OSError, KeyError, ValueError):
    GM = None
try:
    import comcal_bisect as CB
    _p = dict(CB.DEFAULT)
    if 'trot27' in FB_SET:
        _v = FB_SET['trot27']['P']
        _p.update(kp=float(_v['kp_st']), kd=float(_v['kd_st']), gff=float(_v['gff']), kp_sw=float(_v['kp_sw']), kd_sw=float(_v['kd_sw']), g_tau=float(_v['g_tau']))
    FB_SET['comcalb'] = dict(kind='comcalb', P=_p, name='重心キャリブレーション（論文の二分探索）', kp=_p['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except (ImportError, OSError, KeyError, ValueError):
    CB = None
try:
    import gait_guard as GG
    if 'trot27' in FB_SET:
        _p = dict(FB_SET['trot27']['P'], **GG.STEP)
        FB_SET['guard'] = dict(kind='guard', P=_p, name='立つ（押されても耐える）', kp=_p['kp_st'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except ImportError:
    GG = None
try:
    import gait_show as SH
    if 'comcal' in FB_SET:
        _p = dict(SH.DEFAULT, **{k: FB_SET['comcal']['P'][k] for k in ('kp', 'kd', 'gff', 'kp_sw', 'kd_sw', 'g_tau')})
        if 'trot27' in FB_SET:
            _p.update({k: float(FB_SET['trot27']['P'][k]) for k in ('dx', 'sy')})
        for _m, _n in SH.MOTIONS.items():
            FB_SET['show_' + _m] = dict(kind='show', P=dict(_p, motion=_m, loop=True), name='モーション：' + _n, kp=_p['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except ImportError:
    SH = None
try:
    import gait_dance as GD
    with open(GD.PLAN, encoding='utf-8') as _f:
        DANCE_K = float(__import__('json').load(_f).get('scale', 1.0))
    _song, _cuts = GD.load()
    for _c in _cuts:
        if _c['kind'] == 'trot' and 'trot27' in FB_SET:
            _v = FB_SET['trot27']
            FB_SET[_c['button']] = dict(kind='dance_trot', P=dict(_v['P'], cut=_c, beat_s=float(_song['beat_s']), hwv=dict(_v['hwv'])), name='%s %d：%s' % (GD.TITLE, _c['n'], _c['name']), kp=_v['kp'], hwv=dict(_v['hwv']))
        elif _c['kind'] == 'show' and 'show_twist' in FB_SET:
            _v = FB_SET['show_twist']
            FB_SET[_c['button']] = dict(kind='dance_show', P=dict(_v['P'], cut=GD.scaled(_c, DANCE_K), beat_s=float(_song['beat_s']), loop=True), name='%s %d：%s' % (GD.TITLE, _c['n'], _c['name']), kp=_v['kp'], hwv=dict(fwd=0.0, back=0.0, side=0.0, turn=0.0))
except (ImportError, OSError, KeyError, ValueError, TypeError):
    GD = None
for _k, _v in FB_SET.items():
    TROT_DX[_k], TROT_SY[_k], TROT_GFF[_k], TROT_KP[_k], TROT_HWV[_k] = _v['P']['dx'], _v['P']['sy'], _v['P']['gff'], _v['kp'], _v['hwv']
    TROT_SET[_k] = dict(h=_v['P']['h'], dy=0.0, dyf=0.0, duty=0.6, soft=None, lift_n=1.0, lean=None)


class StayPlan:
    def __init__(self, q, T=0.5):
        self.q, self.T = np.array(q, float), float(T)

    def joints(self, t):
        return self.q.copy()

    def name(self, t):
        return '伏せる（その場で力を抜く）'


CC_START = (-0.0228, -0.0077)
CC_DEFAULT = None
CC_ROLL0 = 0.0


class Brain:
    def __init__(self, props, kp=12.0, kd=0.15, solver=None, bal=True, rise='now'):
        self.props, self.kp0, self.kd0, self.bal_on = props, float(kp), float(kd), bool(bal)
        self.rise = rise
        self.hwv = None
        self.spd = 1.0
        self.pose = [G.H0, G.DX0, 0.0]
        self.sag_step = SAG_STEP
        self.pose_user = None
        self.solver = solver or M.Inline(props)
        self.mit_solver = None
        self.why = ''
        self.cc0 = None
        self.cc_file = None
        self.cc = None
        self.reset()

    def reset(self):
        self.mode, self.t = 'off', 0.0
        self.pose_back()
        self.trot_after = None
        self.lead = 0.0
        self.gff, self.gff_want, self.gw = 0.0, 0.0, {l: 1.0 for l in S.LEGS}
        self.sag, self.sag_want, self.sw = 0.0, 0.0, {l: 1.0 for l in S.LEGS}
        self.est = B.Estimator()
        self.gait = G.Trot(run=False)
        self.gait.set_pose(*self.pose)
        self.bal = B.Balancer(self.props, self.solver, self.est)
        self.tgt, self.tgtv, self.on = None, np.zeros(12), False
        self.kp, self.kd, self.ff = np.full(12, self.kp0), np.full(12, self.kd0), np.zeros(12)
        self.kpw, self.kpw_want, self.kpw_v = self.kp0, self.kp0, 0.0
        self.plan = self.q_init = None
        self.n = 0
        self.dn, self.dn_off, self.sit_wait = None, np.zeros(12), False
        self.sit_step = False
        self.sit_gff = False
        self.zero, self.cal, self.cal_corr, self.has_iq = np.zeros(12), None, None, False
        self.fb, self.fb_what, self.bl = None, None, None
        self.att2, self.imu_ok, self.imu_bad, self.imu_s = B.Attitude(), False, 0, None
        self.imu_b = (np.zeros(3), np.array([0.0, 0.0, 9.81]))

    def cc_load(self, path):
        self.cc_file = path
        try:
            with open(path, encoding='utf-8') as f:
                c = json.load(f)
            if all(isinstance(c.get(k), (int, float)) and np.isfinite(c[k]) for k in ('dx', 'sy')):
                self.cc = c
        except (OSError, ValueError, AttributeError):
            pass
        self.cc0 = None
        try:
            with open(os.path.splitext(path)[0] + '_history.jsonl', encoding='utf-8') as f:
                for ln in f:
                    try:
                        c = json.loads(ln)
                    except ValueError:
                        continue
                    if self.cc_good(c) and not c.get('x2'):
                        self.cc0 = c
        except OSError:
            pass
        if self.cc0 is None and self.cc_good(self.cc) and not self.cc.get('x2'):
            self.cc0 = self.cc
        if self.cc and not self.cc_good(self.cc) and self.cc.get('how') != 'bisect':
            self.cc = dict(CC_DEFAULT) if CC_DEFAULT else self.cc0
        if self.cc is None and CC_DEFAULT:
            self.cc = dict(CC_DEFAULT)

    @staticmethod
    def cc_good(c):
        return isinstance(c, dict) and all(isinstance(c.get(k), (int, float)) and np.isfinite(c[k]) for k in ('dx', 'sy')) and bool(c.get('ok')) and not c.get('halt') \
            and all(lo * 1000 + 0.05 < c[k] < hi * 1000 - 0.05 for k, (lo, hi) in (('dx', G.DX_LIM), ('sy', G.SY_LIM)))

    def cc_hist(self):
        if not self.cc_file or not self.cc:
            return
        hist = os.path.splitext(self.cc_file)[0] + '_history.jsonl'
        try:
            if not os.path.exists(hist) and os.path.exists(self.cc_file):
                with open(self.cc_file, encoding='utf-8') as f0:
                    old = f0.read().strip()
                if old:
                    with open(hist, 'a', encoding='utf-8') as fh:
                        fh.write(old.replace('\n', ' ') + '\n')
            with open(hist, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(self.cc, ensure_ascii=False) + '\n')
        except (OSError, ValueError, TypeError):
            pass

    def cc_save(self):
        if self.cc_file and self.cc:
            try:
                os.makedirs(os.path.dirname(self.cc_file), exist_ok=True)
                self.cc_hist()
                tmp = self.cc_file + '.tmp'
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(self.cc, f, ensure_ascii=False)
                os.replace(tmp, self.cc_file)
            except OSError:
                pass

    def foot_xy(self, what):
        if what in ('comcal', 'comcalx2'):
            return CC_START
        if self.cc and what not in ('comcal', 'comcalb', 'comcalx2'):
            return float(np.clip(self.cc['dx'] / 1000, *G.DX_LIM)), float(np.clip(self.cc['sy'] / 1000, *G.SY_LIM))
        return TROT_DX[what], TROT_SY[what]

    def pose_back(self):
        if self.pose_user is not None:
            (self.pose[0], self.pose[2], self.bal_on), self.pose_user = self.pose_user, None

    def to_hold(self):
        att, self.est = self.est.att, B.Estimator()
        self.est.att = att
        self.mode = 'hold'
        self.trot_after, self.lead = None, 0.0
        self.gff, self.gff_want, self.gw = 0.0, 0.0, {l: 1.0 for l in S.LEGS}
        self.sag, self.sag_want, self.sw = 0.0, 0.0, {l: 1.0 for l in S.LEGS}
        if self.plan is not None and getattr(self.plan, 'keep', False):
            pos, _r, feet = self.plan.at(self.plan.T)
            rel = {l: feet[l] - pos - S.H[l] for l in S.LEGS}
            self.gait = G.Trot(run=False, dx=float(np.mean([rel[l][0] for l in S.LEGS])), h=float(-np.mean([rel[l][2] for l in S.LEGS])))
            self.gait.feet = {l: rel[l].copy() for l in S.LEGS}
        else:
            self.gait = G.Trot(run=False, dx=0.0)
            self.gait.set_pose(*self.pose)
        self.bal = B.Balancer(self.props, self.solver, self.est)

    def stand_now(self, q):
        self.est.att.start()
        self.imu_start()
        self.plan = None
        self.tgt, self.on = np.asarray(q, float).copy(), True
        self.to_hold()

    def can(self):
        tr = self.mode == 'hold' and not getattr(self, 'trot_after', None)
        c = dict(stand=self.mode == 'off', trot=tr, **{k: tr and (k not in FB_SET or (self.imu_ok and self.has_iq and not self.imu_bad)) for k in TROT_DX}, stop=self.mode == 'trot' or self.waiting(), home=True,
                 push=self.mode in ('up',) + WALKING, cal=self.mode == 'off',
                 sit=(self.mode in ('boot', 'up') and not self.sit_wait) or (self.mode == 'hold' and not self.gait.on),
                 calstop=self.mode == 'cal' and self.cal.phase in calib.RUN,
                 calgo=self.mode == 'cal' and self.cal.phase in calib.WAIT_JA)
        if 'diag' in c and self.fb is not None and self.fb_what == 'diag':
            c['diag'] = self.mode == 'trot' and self.fb.can_flip()
        return c

    def waiting(self):
        return self.mode == 'hold' and self.lead > 0 and bool(self.trot_after) and FB_SET.get(self.trot_after, {}).get('kind', '').startswith(('dance_', 'show'))

    def event(self, e):
        if 'do' in e:
            what = e['do']
            if not self.can().get(what):
                return False
            if what == 'home':
                self.reset()
            elif what == 'trot':
                self.gait.start()
                self.mode = 'trot'
            elif what == 'diag' and self.fb is not None:
                return bool(self.fb.flip())
            elif what in TROT_DX:
                if self.mode != 'hold' or self.trot_after:
                    return False
                own, self.why = TROT_SET.get(what), ''
                if own is not None:
                    self.pose_user = self.pose_user or (self.pose[0], self.pose[2], self.bal_on)
                    if self.bal_on:
                        self.bal_on = False
                        self.ff[:] = 0
                    self.gait.set_pose(h=own['h'], dy=own['dy'], dyf=own['dyf'])
                    self.pose[0], self.pose[2] = self.gait.h_want, self.gait.dy_want
                elif self.pose_user is not None:
                    self.pose_back()
                    self.gait.set_pose(h=self.pose[0], dy=self.pose[2], dyf=0.0)
                self.gait.dy_v = SET_IN_V if own or self.gait.dyf != 0.0 else None
                self.gait.duty = own['duty'] if own else TROT_DUTY0
                self.gait.soft = own['soft'] if own else None
                self.gait.soft_want = 'keep'
                self.gait.sx = own.get('sx') if own else None
                self.gait.set_want = None
                self.gait.lift_n = own['lift_n'] if own else 1.0
                self.gait.lean = own['lean'] if own else None
                self.gait.back = own.get('back') if own else None
                self.sag_step = (own.get('sag_step') if own else None) or SAG_STEP
                _dx, _sy = self.foot_xy(what)
                self.gait.set_pose(dx=_dx, sy=_sy)
                self.gait.T0, self.gait.lift = TROT_T.get(what, TROT_T0), TROT_LIFT.get(what, TROT_LIFT0)
                self.gait.lift_want, self.spd = None, 1.0
                self.hwv = TROT_HWV.get(what)
                self.gff_want = TROT_GFF.get(what, 0.0)
                self.sag_want = TROT_SAG.get(what, 0.0)
                self.kp_to(TROT_KP.get(what, self.kp0))
                self.sit_gff = False
                self.pose[1] = self.gait.dx_want
                self.trot_after = what
                self.lead = 0.0
                if GD is not None and FB_SET.get(what, {}).get('kind', '').startswith(('dance_', 'show')):
                    try:
                        self.lead = float(np.clip(float(e.get('lead') or 0.0), 0.0, GD.LEAD_MAX))
                    except (TypeError, ValueError):
                        self.lead = 0.0
            elif what == 'stop':
                if self.waiting():
                    self.trot_after, self.lead = None, 0.0
                else:
                    (self.fb or self.gait).stop()
                    self.mode = 'tstop'
            elif what == 'sit':
                self.trot_after, self.lead = None, 0.0
                own = self.pose_user is not None and self.mode == 'hold' and (self.gait.dy_want, self.gait.dyf_want) != (0.0, 0.0)
                if not own:
                    self.gff_want = self.sag_want = 0.0
                    self.kp_to(self.kp0)
                if self.mode == 'up' and self.plan.lifting(self.t):
                    self.sit_wait = True
                elif self.mode == 'hold' and (self.gait.dy != 0.0 or self.gait.dy_want != 0.0 or self.gait.dyf != 0.0):
                    self.gait.dy_want = self.gait.dyf_want = 0.0
                    self.gait.dy_v, self.gait.lift_n = (SET_IN_V if own else None), 1.0
                    self.sit_step = True
                elif self.mode in WALKING and not self.pre_off():
                    self.sit_gff = True
                else:
                    self.start_down()
            elif what == 'cal':
                if self.tgt is None or not self.has_iq:
                    self.why = 'モーターの電流が読めないのでキャリブレーションできません' if self.tgt is not None else ''
                    return False
                self.why = ''
                self.cal = calib.Calib(self.tgt, self.kp0, self.kd0)
                self.on, self.mode = False, 'cal'
            elif what == 'calgo':
                self.cal.go()
            elif what == 'calstop':
                self.cal.stop('止めました（原点は前のまま）')
            elif what == 'stand':
                if self.tgt is None:
                    return False
                try:
                    self.plan = standup.rise_from_q(self.tgt, self.rise, DT)
                except S.Unreachable as x:
                    self.why = '起動時姿勢から遠いので起き上がれません（%s）' % x
                    return False
                self.why = ''
                self.est.att.start()
                self.imu_start()
                self.q_init = self.tgt.copy()
                self.on, self.mode, self.t = True, 'boot', 0.0
            return True
        if self.fb is not None and any(k in e for k in ('pose', 'gff', 'soft', 'gset', 'kp')):
            return False
        if 'pose' in e:
            try:
                v = [float(x) for x in e['pose']]
            except (TypeError, ValueError):
                return False
            if len(v) not in (2, 3, 4, 5, 7) or not all(np.isfinite(v)):
                return False
            if len(v) == 7:
                lift, spd = float(np.clip(v[5], *LIFT_LIM)), float(np.clip(v[6], *SPD_LIM))
                if self.gait.soft is not None:
                    try:
                        G.SoftLift(lift, (1 - self.gait.duty) * self.gait.T, *self.gait.soft)
                    except ValueError:
                        return False
                self.gait.lift_want, self.spd = lift, spd
                v = v[:5]
            self.gait.set_pose(*v[:3], sy=v[3] if len(v) > 3 else None)
            if len(v) > 4:
                self.gait.set_pose(dyf=v[4] - self.gait.dy_want)
            self.pose = [self.gait.h_want, self.gait.dx_want, self.gait.dy_want]
            if self.sit_step:
                self.gait.dy_want = self.gait.dyf_want = 0.0
            return True
        if 'gff' in e:
            try:
                g = float(e['gff'])
            except (TypeError, ValueError):
                return False
            if self.mode != 'trot' or self.sit_gff or not np.isfinite(g):
                return False
            self.gff_want = float(np.clip(g, 0.0, 1.0))
            return True
        if 'soft' in e:
            s = e['soft']
            if self.mode != 'trot' or self.sit_gff:
                return False
            if s is not None:
                try:
                    va, zc = float(s[0]), float(s[1])
                    G.SoftLift(self.gait.lift, (1 - self.gait.duty) * self.gait.T, va, zc)
                except (TypeError, ValueError, IndexError):
                    return False
                if not (0.05 <= va <= 1.0 and 0.0 < zc <= 0.04):
                    return False
                s = (va, zc)
            self.gait.soft_want = s
            return True
        if 'gset' in e:
            if self.mode != 'trot' or self.sit_gff:
                return False
            try:
                sx, duty, lift = e['gset']
                sx, duty, lift = (None if sx is None else float(sx)), float(duty), float(lift)
                if self.gait.soft is not None:
                    G.SoftLift(lift, (1 - duty) * self.gait.T, *self.gait.soft)
            except (TypeError, ValueError):
                return False
            if not ((sx is None or 0.5 <= sx <= 0.9) and 0.55 <= duty <= 0.8 and 0.02 <= lift <= 0.10):
                return False
            self.gait.set_want = (sx, duty, lift)
            return True
        if 'kp' in e:
            try:
                k = float(e['kp'])
            except (TypeError, ValueError):
                return False
            if self.mode != 'trot' or self.sit_gff or not np.isfinite(k) or not KP_LIM[0] <= k <= KP_LIM[1]:
                return False
            self.kp_to(k)
            return True
        if 'rise' in e:
            if e['rise'] not in standup.RISE:
                return False
            self.rise = e['rise']
            return True
        if 'bal' in e:
            self.bal_on = bool(e['bal'])
            if self.pose_user is not None:
                self.pose_user = (*self.pose_user[:2], self.bal_on)
            if not self.bal_on and self.mode == 'recover':
                self.gait.stop()
            self.ff[:] = 0
            return True
        if 'gains' in e:
            self.kp0, self.kd0 = map(float, e['gains'])
            self.kpw = self.kpw_want = self.kp0
            return True
        if 'props' in e:
            self.props = e['props']
            self.solver.close()
            self.solver = type(self.solver)(self.props, lat=self.solver.lat, **({'block': self.solver.block, 'cpu': self.solver.cpu} if hasattr(self.solver, 'block') else {}))
            self.bal = B.Balancer(self.props, self.solver, self.est)
            return True
        return False

    def pre_off(self):
        return self.gff == 0.0 and self.sag == 0.0 and self.kpw == self.kp0

    def kp_to(self, k):
        self.kpw_want = float(k)
        self.kpw_v = max(abs(self.kpw_want - self.kpw) / KP_ON, 1e-6)

    def start_down(self):
        try:
            self.dn = standup.lower_from_q(self.tgt)
            self.dn_off = self.tgt - self.dn.joints(0)
        except (S.Unreachable, ValueError, FloatingPointError):
            self.dn, self.dn_off = StayPlan(self.tgt), np.zeros(12)
        self.pose_back()
        self.mode, self.t, self.sit_wait, self.sit_gff = 'down', 0.0, False, False
        self.ff = np.zeros(12)

    def read_imu(self, sens):
        if 'imu' in sens:
            im = sens['imu']
            if im is not None and np.all(np.isfinite(im)):
                self.imu_s, self.imu_bad = np.asarray(im, float).copy(), 0
            else:
                self.imu_bad += 1
                if self.imu_s is not None:
                    self.imu_s = np.r_[self.imu_s[:3], np.zeros(3)]
        else:
            self.imu_s, self.imu_bad = np.r_[RR @ np.asarray(sens['acc'], float), RR @ np.asarray(sens['gyro'], float)], 0
        if self.imu_s is not None:
            self.imu_b = (RR.T @ self.imu_s[3:], RR.T @ self.imu_s[:3])

    def imu_start(self):
        c = np.array(self.att2.cal[-IMU_CAL_N:])
        self.imu_ok = bool(len(c) >= IMU_CAL_N and np.std(c[:, :3], 0).max() < IMU_STILL and abs(float(np.linalg.norm(c[:, 3:].mean(0))) - B.G0) < 1.5)
        if self.imu_ok:
            self.att2.cal = list(c)
        self.att2.start()
        if not self.imu_ok:
            self.att2.cal = []

    def cmd_now(self):
        return self.fb.cmd if self.fb is not None else self.gait.cmd

    def fb_row(self):
        return None if self.fb is None else self.fb.row()

    def fb_start(self, what):
        s = FB_SET[what]
        if self.cc and what not in ('comcal', 'comcalb', 'comcalx2'):
            _dx, _sy = self.foot_xy(what)
            s = dict(s, P=dict(s['P'], dx=_dx, sy=_sy))
        feet = {l: S.fk(l, self.tgt[3 * i], self.tgt[3 * i + 1], float(S.tout_of(self.tgt[3 * i + 2]))) for i, l in enumerate(S.LEGS)}
        if s['kind'] in ('comcal', 'diag'):
            fb = (CC.ComCal(self.props, dict(s['P'], ref=CC_START, roll0=np.radians(CC_ROLL0))) if s['kind'] == 'comcal' else CC.DiagHold(self.props, s['P']))
            fb.att = self.att2
            fb.o = np.mean([feet[l][:2] - np.array([0.0, S.SIDE[l] * S.D_OFF]) for l in S.LEGS], 0)
        elif s['kind'] == 'comcalb':
            fb = CB.ComCalB(self.props, s['P'])
            fb.att = self.att2
            fb.o = np.mean([feet[l][:2] - np.array([0.0, S.SIDE[l] * S.D_OFF]) for l in S.LEGS], 0)
        elif s['kind'] == 'show':
            fb = SH.Show(self.props, s['P'])
            fb.att = self.att2
            fb.o = np.mean([feet[l][:2] - np.array([0.0, S.SIDE[l] * S.D_OFF]) for l in S.LEGS], 0)
        elif s['kind'] == 'dance_show':
            fb = GD.CutShow(self.props, s['P'])
            fb.att = self.att2
            fb.o = np.mean([feet[l][:2] - np.array([0.0, S.SIDE[l] * S.D_OFF]) for l in S.LEGS], 0)
        elif s['kind'] == 'dance_trot':
            fb = GD.CutTrot(self.props, s['P'])
            fb.att, fb.started = self.att2, True
            fb.kpl[:], fb.kdl[:] = self.kpw, self.kd0
        elif s['kind'] == 'mit':
            fb = GM.MitTrot(self.props, s['P'], solver=self.mit_solver or self.solver)
            fb.att = self.att2
            fb.kp0, fb.kd0 = self.kpw, self.kd0
        elif s['kind'] in ('trot', 'guard'):
            fb = (GG.Guard if s['kind'] == 'guard' else GF.FbTrot)(self.props, s['P'])
            fb.att, fb.started = self.att2, True
            fb.kpl[:], fb.kdl[:] = self.kpw, self.kd0
        else:
            fb = GW.Walk(s['P'], self.props)
            fb.est.att = self.att2
            fb.zt = {l: float(feet[l][2]) for l in S.LEGS}
            fb.kp_tau, fb.kpl = FB_KP_TAU, np.full(12, self.kpw)
            fb.start()
        fb.feet = {l: feet[l].copy() for l in S.LEGS}
        fb.up0 = {l: feet[l][:2].copy() for l in S.LEGS}
        fb.tgt = self.tgt.copy()
        self.fb, self.fb_what, self.trot_after, self.mode = fb, what, None, 'trot'
        self.bl = (self.kp.copy(), self.kd.copy(), self.ff.copy(), np.zeros(12), 0.0)

    def fb_tick(self, sens, want):
        fb = self.fb
        if self.imu_bad and not fb.halt:
            if hasattr(fb, 'abort'):
                fb.abort('IMU が読めなくなった')
            else:
                fb.stop()
            self.mode, self.why = 'tstop', 'IMU が読めなくなったので止めました'
        o = fb.tick(dict(q=sens['q'], iq=sens['iq'], imu=self.imu_s, gyro=self.imu_b[0], acc=self.imu_b[1]), want if self.mode == 'trot' else (0, 0, 0))
        if getattr(fb, 'auto', False) and self.mode == 'trot':
            self.mode = 'tstop'
        q1, kp, kd, ff = o['tgt'], o['kp'], o['kd'], o['ff']
        if fb.halt and (fb.stopped() or self.imu_bad):
            fb.vs = max(0.0, fb.vs - DT / FB_OFF)
        off = getattr(fb, 'tilt_off_deg', None)
        lim = FB_TILT_OFF if off else FB_TILT
        tilt = (off() if off else fb.tilt_deg()) > lim
        if off and self.imu_bad:
            fb.blind = True
        if tilt and ((CC is not None and isinstance(fb, CC.DiagHold)) or (SH is not None and isinstance(fb, SH.Show))):
            if not fb.halt:
                fb.stop()
                self.mode, self.why = 'tstop', '%s %.0f° を越えたので、上げていた足を下ろして 4 本で立ちました' % ('目標の傾きとのずれが' if off else '傾きが', lim)
            tilt = False
        if tilt or (fb.stopped() and fb.vs == 0.0):
            if getattr(fb, 'why', ''):
                self.why = fb.why
            if tilt:
                self.why = '%s %.0f° を越えたので、その姿勢で止めました' % ('目標の傾きとのずれが' if off else '傾きが', lim)
            self.gait.feet = {l: S.fk(l, q1[3 * i], q1[3 * i + 1], float(S.tout_of(q1[3 * i + 2]))) for i, l in enumerate(S.LEGS)}
            self.gw = {l: 1.0 for l in S.LEGS}
            if CC is not None and type(fb) is CC.ComCal:
                old, self.cc = self.cc, dict(fb.summary(), at=time.strftime('%Y-%m-%d %H:%M:%S'), **(dict(x2=True) if self.fb_what == 'comcalx2' else {}))
                if self.cc_good(self.cc):
                    self.cc_save()
                    if not self.cc.get('x2'):
                        self.cc0 = self.cc
                else:
                    self.cc_hist()
                    self.cc = old
                g = self.gait
                g.dx = g.dx_want = float(np.clip(fb.o[0], *G.DX_LIM)); g.sy = g.sy_want = float(np.clip(fb.o[1], *G.SY_LIM)); self.pose[1] = g.dx_want
            if CB is not None and type(fb) is CB.ComCalB:
                if fb.done and not fb.halt and getattr(fb, 'conv', False):
                    self.cc = dict(fb.summary(), at=time.strftime('%Y-%m-%d %H:%M:%S'))
                    self.cc_save()
                g = self.gait
                g.dx = g.dx_want = float(np.clip(fb.o[0], *G.DX_LIM)); g.sy = g.sy_want = float(np.clip(fb.o[1], *G.SY_LIM)); self.pose[1] = g.dx_want
            self.kpw = self.kpw_want = float(TROT_KP[self.fb_what])
            self.bl = (kp.copy(), kd.copy(), ff.copy(), q1 - self.gait.joints(), 0.0)
            if getattr(fb, 'blind', False):
                self.imu_ok, self.att2.cal = False, []
            self.fb, self.mode = None, 'hold'
        return q1, kp, kd, ff

    def blend(self, q1, kp, kd, ff):
        k0, d0, f0, dq, t = self.bl
        t += DT
        u = 1 - S.minjerk(min(1.0, t / FB_BLEND))
        self.bl = None if t >= FB_BLEND else (k0, d0, f0, dq, t)
        return q1 + dq * u, kp + (k0 - kp) * u, kd + (d0 - kd) * u, ff + (f0 - ff) * u

    def status(self):
        lab = '起き上がる：' + self.plan.name(self.t) if self.mode == 'up' else LABEL[self.mode]
        if self.fb is not None:
            lab = FB_SET[self.fb_what]['name'] + ('：止めています' if self.mode == 'tstop' else '')
            if FB_SET[self.fb_what]['kind'] != 'mit':
                lab += '・早い着地 %d・遅い着地 %d' % tuple(int(x) for x in self.fb.row()[-2:])
            if FB_SET[self.fb_what]['kind'] == 'guard':
                lab = self.fb.label() + ('（止めています）' if self.mode == 'tstop' else '')
            if FB_SET[self.fb_what]['kind'] in ('comcal', 'diag', 'comcalb', 'show'):
                lab = ('倍速' if self.fb_what == 'comcalx2' else '') + self.fb.label() + ('（止めています）' if self.mode == 'tstop' and (self.fb_what in ('comcal', 'comcalb', 'comcalx2') or FB_SET[self.fb_what]['kind'] == 'show') else '')
            if FB_SET[self.fb_what]['kind'] in ('dance_show', 'dance_trot'):
                lab = self.fb.label() + ('（止めています）' if self.mode == 'tstop' and not getattr(self.fb, 'auto', False) else '')
        if self.mode == 'hold' and self.trot_after:
            _dx, _sy = self.foot_xy(self.trot_after)
            lab = '%s：足の位置を %.0f mm へ寄せています' % (FB_SET[self.trot_after]['name'] if self.trot_after in FB_SET else 'トロット V' + self.trot_after[4:], _dx * 1000)
            if _sy:
                lab += '・横へ %+.0f mm（＋で左）' % (_sy * 1000)
            if self.cc and self.trot_after not in ('comcal', 'comcalb', 'comcalx2'):
                lab += '（重心キャリブレーションの値）'
            if self.trot_after in TROT_SET and self.gait.h != self.gait.h_want:
                lab += '・胴体の高さ %.0f mm' % (TROT_SET[self.trot_after]['h'] * 1000)
            if FB_SET.get(self.trot_after, {}).get('kind', '').startswith(('dance_', 'show')):
                lab = FB_SET[self.trot_after]['name'] + ('（あと %d 秒）' % int(np.ceil(self.lead - 1e-9)) if self.lead > 0 else '（始めます）')
        if self.mode in WALKING and self.gff_want > 0:
            lab += '・重力の補償 %.0f %%' % (self.gff * 100)
        if self.mode in WALKING and (self.kpw != self.kp0 or self.kpw_want != self.kp0):
            lab += '・Kp %.1f' % self.kpw
        if self.mode in WALKING and self.sag_want > 0:
            lab += '・脚の伸ばし %.0f %%' % (self.sag * 100)
        if self.mode == 'hold' and FB_SET and not self.trot_after and not (self.imu_ok and self.has_iq and not self.imu_bad):
            lab += ('（IMU の零点を測っています。動かさないで 1 秒）' if self.imu_s is not None and not self.imu_bad else '（IMU が読めないので V27・V28 は使えません）') if self.has_iq else '（電流が読めないので V27・V28 は使えません）'
        if self.mode in ('boot', 'up'):
            lab = standup.RISE_JA.get(self.rise, '') + ' ' + lab
        if self.mode in ('boot', 'up') and self.rise in ('back', 'keep') and getattr(self.plan, 'kind', 'back 50') != 'back 50':
            lab += '（%s）' % {'now': '足先は置かずにその場で'}.get(self.plan.kind, '足先を後ろ %s mm' % self.plan.kind.split()[-1])
        if self.mode == 'down' and self.t > self.dn.T:
            lab = '力を抜いています'
        if self.mode == 'cal':
            lab += '：' + self.cal.name()
        g = self.gait
        R2 = B._qmat(self.att2.q)
        return dict(mode=self.mode, s=lab, can=self.can(), bal=self.bal_on, why=self.why, rise=self.rise,
                    pose=dict(h=round(self.pose[0] * 1000, 1), dx=round(self.pose[1] * 1000, 1), h_now=round(g.h * 1000, 1), dx_now=round(g.dx * 1000, 1),
                              dy=round(self.pose[2] * 1000, 1), dy_now=round(g.dy * 1000, 1),
                              df=round((g.dy_want + g.dyf_want) * 1000, 1), df_now=round((g.dy + g.dyf) * 1000, 1), sy=round(g.sy_want * 1000, 1), sy_now=round(g.sy * 1000, 1),
                              h_lim=[x * 1000 for x in G.H_LIM], dx_lim=[x * 1000 for x in G.DX_LIM], dy_lim=[x * 1000 for x in G.DY_LIM],
                              df_lim=[x * 1000 for x in G.DY_LIM], sy_lim=[x * 1000 for x in G.SY_LIM],
                              lift=round((g.lift if g.lift_want is None else g.lift_want) * 1000, 1), lift_now=round(g.lift * 1000, 1), spd=self.spd,
                              lift_lim=[x * 1000 for x in LIFT_LIM], spd_lim=list(SPD_LIM)),
                    cal=None if self.cal_corr is None else np.round(self.cal_corr, 2).tolist(),
                    calp=self.cal.phase if self.mode == 'cal' else '',
                    cmd=np.round(self.cmd_now(), 3).tolist() if self.mode in ('trot', 'tstop') else [0, 0, 0],
                    cc=self.cc,
                    imu=dict(ok=bool(self.imu_ok), r=round(float(np.degrees(np.arctan2(R2[2, 1], R2[2, 2]))), 1), p=round(float(-np.degrees(np.arcsin(np.clip(R2[2, 0], -1, 1)))), 1)))

    def tick(self, sens, want=(0, 0, 0)):
        q = np.asarray(sens['q'], float) + self.zero
        sens = dict(sens, q=q)
        self.has_iq = sens.get('iq') is not None
        self.n += 1
        self.read_imu(sens)
        if self.mode == 'cal':
            c = self.cal
            self.tgt, self.tgtv, self.kp, self.kd, self.on, done = c.tick(q, sens['iq'], DT)
            self.ff = np.zeros(12)
            if done:
                if c.corr is not None:
                    self.zero, self.cal_corr = self.zero + c.corr, c.corr
                self.why, self.mode = c.why, 'off'
                self.est = B.Estimator()
                self.att2, self.imu_ok = B.Attitude(), False
                self.bal = B.Balancer(self.props, self.solver, self.est)
            return self.out()
        if self.mode == 'off':
            self.est.att.calibrate(np.asarray(sens['gyro'], float), np.asarray(sens['acc'], float))
            if self.imu_s is not None and not self.imu_bad:
                self.att2.calibrate(*self.imu_b)
            self.fb = self.bl = None
            self.tgt, self.tgtv, self.on = q.copy(), np.zeros(12), False
            return self.out()
        if self.fb is None and self.imu_s is not None:
            self.att2.update(*self.imu_b, DT)
        if self.mode == 'down':
            self.t += DT
            u = min(1.0, self.t / self.dn.T)
            q1 = self.dn.joints(min(self.t, self.dn.T)) + self.dn_off * (1 - u)
            g = float(np.clip(1 - (self.t - self.dn.T) / DOWN_CUT, 0.0, 1.0))
            self.tgtv = (q1 - self.tgt) / DT
            self.tgt, self.kp, self.kd, self.ff = q1, np.full(12, self.kp0 * g), np.full(12, self.kd0), np.zeros(12)
            if self.t >= self.dn.T + DOWN_CUT:
                self.mode, self.on = 'off', False
            return self.out()
        walking = self.mode in WALKING
        self.est.update(sens, DT, self.gait.stance() if walking else {l: True for l in S.LEGS})
        q0 = self.tgt
        q1 = q0
        kp, kd, ff = np.full(12, self.kp0), np.full(12, self.kd0), np.zeros(12)
        if self.mode == 'boot':
            self.t += DT
            q1 = self.q_init + (self.plan.joints(0) - self.q_init) * S.minjerk(min(1, self.t / BOOT_MOVE))
            if self.t >= BOOT_T:
                self.mode, self.t = 'up', 0.0
        elif self.mode == 'up':
            self.t = min(self.t + DT, self.plan.T)
            q1 = self.plan.joints(self.t)
            if self.sit_wait and not self.plan.lifting(self.t):
                self.tgtv = (q1 - q0) / DT
                self.tgt = q1
                self.start_down()
                return self.out()
            if self.t >= self.plan.T:
                self.to_hold()
        elif self.fb is not None:
            q1, kp, kd, ff = self.fb_tick(sens, want)
            if self.bl is not None and self.fb is not None:
                q1, kp, kd, ff = self.blend(q1, kp, kd, ff)
        elif walking:
            g = self.gait
            if not self.imu_ok and self.mode == 'hold' and not g.on and self.imu_s is not None and not self.imu_bad:
                self.att2.calibrate(*self.imu_b)
                if len(self.att2.cal) >= IMU_CAL_N:
                    self.imu_start()
                    if not self.imu_ok:
                        self.att2.cal = []
            if self.mode == 'hold' and not g.on and g.in_moving() and not (self.trot_after in TROT_SET) and (self.sit_step or (g.h == g.h_want and g.dx == g.dx_want)):
                g.start()
                g.stop()
                self.mode = 'tstop'
            elif self.mode == 'hold' and self.sit_step and not g.on:
                self.gff_want = self.sag_want = 0.0
                if self.kpw_want != self.kp0:
                    self.kp_to(self.kp0)
                if self.pre_off():
                    self.sit_step = False
                    self.tgtv = np.zeros(12)
                    self.start_down()
                    return self.out()
            if self.mode == 'hold' and self.trot_after and not g.on and g.dx == g.dx_want and g.h == g.h_want and g.sy == g.sy_want:
                if self.trot_after in FB_SET:
                    if self.gff == self.gff_want and self.kpw == self.kpw_want and self.sag == self.sag_want:
                        if self.lead > 0:
                            self.lead = max(0.0, self.lead - DT)
                        else:
                            self.fb_start(self.trot_after)
                else:
                    if self.trot_after not in TROT_SET:
                        g.dy_v = None
                    self.trot_after = None
                    g.start()
                    self.mode = 'trot'
            if self.sit_gff and self.pre_off() and not self.sit_step:
                self.tgtv = np.zeros(12)
                self.start_down()
                return self.out()
            if self.mode != 'trot':
                want = (0, 0, 0)
            self.gff += float(np.clip(self.gff_want - self.gff, -DT / GFF_ON, DT / GFF_ON))
            self.sag += float(np.clip(self.sag_want - self.sag, -DT / SAG_ON, DT / SAG_ON))
            self.kpw += float(np.clip(self.kpw_want - self.kpw, -DT * self.kpw_v, DT * self.kpw_v))
            kp = np.full(12, self.kpw)
            if self.bal_on:
                q1, km, dm, ff = self.bal.step(self.gait, want, DT)
                kp, kd = kp * km, kd * dm
                if self.mode == 'hold' and self.gait.on:
                    self.mode = 'recover'
            else:
                q1 = self.gait.step(DT, want)
                st = self.gait.stance()
                for l in S.LEGS:
                    self.gw[l] = float(np.clip(self.gw[l] + (DT / GFF_STEP if st[l] else -DT / GFF_STEP), 0.0, 1.0))
                    self.sw[l] = float(np.clip(self.sw[l] + (DT / self.sag_step if st[l] else -DT / self.sag_step), 0.0, 1.0))
                if self.gff > 0:
                    ff = self.gff * grav_ff(q1, self.gw, self.props)
                if self.sag > 0:
                    q1 = stretch(q1, self.gait.feet, self.sw, self.props, self.sag)
            if self.mode in ('recover', 'trot', 'tstop') and not self.gait.on and self.fb is None:
                self.mode = 'hold'
            if self.bl is not None:
                q1, kp, kd, ff = self.blend(q1, kp, kd, ff)
        tl = self.est.tilt()
        if hasattr(self.fb, 'tilt_off_deg'):
            tl = min(tl, self.fb.tilt_off_deg())
        if self.mode != 'fall' and tl > FALL_DEG:
            q1, self.mode = q0, 'fall'
        if self.mode == 'fall':
            q1, ff = q0, np.zeros(12)
            self.fb = self.bl = None
        self.tgtv = (q1 - q0) / DT
        self.tgt, self.kp, self.kd, self.ff = q1, kp, kd, ff
        return self.out()

    def out(self):
        demo = self.fb is not None and FB_SET[self.fb_what]['kind'] in ('dance_show', 'dance_trot')
        return dict(tgt=self.tgt - self.zero, tgtv=self.tgtv, kp=self.kp, kd=self.kd, ff=self.ff, on=self.on, interp=demo)


def share(q, w, W, c):
    c = np.array(c)
    P = np.array([S.H[l][:2] + S.fk(l, q[3 * i], q[3 * i + 1], float(S.tout_of(q[3 * i + 2])))[:2] for i, l in enumerate(S.LEGS)])
    wv = np.array([max(w[l], 1e-6) for l in S.LEGS])
    A = np.vstack([np.ones(4), P[:, 0] - c[0], P[:, 1] - c[1]])
    b = np.array([W, 0.0, 0.0])
    Wd = np.diag(wv)
    f = Wd @ A.T @ np.linalg.solve(A @ Wd @ A.T + 1e-6 * np.eye(3), b)
    return np.clip(f, 0.0, W) * np.minimum(1.0, wv / 1e-3)


def stretch(q, feet, w, props, gain):
    W = props['m'] * 9.81
    f = share(q, {l: w[l] * w[l] * (3 - 2 * w[l]) for l in S.LEGS}, W, SAG_C)
    q = q.copy()
    for i, l in enumerate(S.LEGS):
        p = feet[l].copy()
        p[2] -= gain * (f[i] - W / 4) / LEG_K
        try:
            q[3 * i:3 * i + 3] = S.ik(l, p, check=False)[:3]
        except S.Unreachable:
            pass
    return q


def grav_ff(q, w, props):
    f = share(q, w, props['m'] * 9.81, props['c'][:2])
    out = np.zeros(12)
    for i, l in enumerate(S.LEGS):
        out[3 * i:3 * i + 3] = M.torque_map(l, q[3 * i:3 * i + 3], np.eye(3)) @ np.array([0.0, 0.0, f[i]]) / S.N
    return out


def apply(dog, o):
    v0 = dog.tgtv
    dog.tgt, dog.tgtv = np.array(o['tgt'], float), np.array(o['tgtv'], float)
    dog.ext = [(dog.tgtv - v0) / DT, 0.0, 1.5 * DT] if o.get('interp') else None
    dog.kp, dog.kd, dog.ff = np.array(o['kp'], float), np.array(o['kd'], float), np.array(o['ff'], float)
    dog.on[:] = bool(o['on'])

