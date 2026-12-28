import os
import sys

import mujoco
import numpy as np

import simlib as S
import standup
from standup import Plan

RUNS = os.path.join(S.OUT, 'runs')
os.makedirs(RUNS, exist_ok=True)
LIE = np.tile([0.0, -66.573, -48.9012], 4)
Z_LIE = 0.1244
STAND_H = 0.400


def lie_state():
    dog = S.Dog()
    dog.set_pose(LIE, Z_LIE)
    for _ in range(3000):
        dog.step()
    return dog


def feet_now():
    return {l: np.array([0, 0, Z_LIE]) + S.H[l] + S.fk(l, 0, -66.573, 156.0) for l in S.LEGS}


def check(plan, dt=0.005):
    t = np.arange(0, plan.T + dt / 2, dt)
    q = np.array([plan.joints(x) for x in t])
    w = np.abs(np.diff(q, axis=0)) / dt
    return q, w.max(0)


def off_state(mu_foot=0.8, mu_body=0.35):
    f = os.path.join(S.OUT, 'off_qpos.npy')
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(S.XML):
        dog = S.Dog(mu_foot=mu_foot)
        dog.set_pose(LIE, Z_LIE)
        kp0 = dog.kp.copy()
        for k in range(18000):
            w = max(0, 1 - max(0, k - 1000) / 6000)
            dog.kp, dog.kd = kp0 * w, np.full(12, 0.15) * w
            dog.on[:] = w > 0
            dog.step()
        np.save(f, dog.d.qpos)
    return np.load(f)


def off_feet():
    dog = S.Dog()
    dog.d.qpos[:] = off_state()
    mujoco.mj_forward(dog.m, dog.d)
    return {l: dog.foot_w(l) for l in S.LEGS}, float(dog.d.qpos[2]), dog.q_deg()


def run(plan, kp=12., kd=.15, mu_foot=0.8, mu_body=0.35, hold=2.0, settle=1.0, name=None, verbose=True, start_off=False):
    dog = S.Dog(kp, kd, mu_foot, mu_body)
    if start_off:
        dog.d.qpos[:] = off_state()
        mujoco.mj_forward(dog.m, dog.d)
    else:
        dog.set_pose(LIE, Z_LIE)
    q_init = dog.q_deg()
    rec = S.Rec(dog)
    dt = dog.m.opt.timestep
    start = plan.joints(0)
    for _ in range(int(settle / dt)):
        s = min(1, dog.d.time / (settle * 0.6))
        dog.tgt = q_init + (start - q_init) * S.minjerk(s)
        dog.tgtv[:] = 0
        dog.step()
        rec.tick()
    n = int(plan.T / dt)
    f0 = None
    up = 4
    for k in range(n):
        if k % up == 0:
            q0 = plan.joints(k * dt)
            q1 = plan.joints(min((k + up) * dt, plan.T))
        a = (k % up) / up
        dog.tgt = q0 + (q1 - q0) * a
        dog.tgtv = (q1 - q0) / (up * dt)
        dog.step()
        rec.tick()
    dog.tgt, dog.tgtv = plan.joints(plan.T), np.zeros(12)
    for _ in range(int(hold / dt)):
        dog.step()
        rec.tick()
    t = rec.arr('t')
    iq = rec.arr('iq')
    other = rec.arr('other')
    rp = rec.arr('rpy')
    z = rec.arr('z')
    err = rec.arr('q') - rec.arr('tgt')
    pk = np.abs(iq).reshape(-1, 4, 3).max(0)
    res = dict(peak=pk, peak_all=np.abs(iq).max(0).reshape(4, 3), zend=z[-1], rpy_end=rp[-1], rpy_max=np.abs(rp[:, :2]).max(0),
               body_contact_last=float(t[np.where(other > 1)[0][-1]]) if (other > 1).any() else 0.0,
               selfhit=rec.selfhit, err=np.abs(err).max(0).reshape(4, 3), sat=float((np.abs(iq) > 7.3).any(1).mean() * (t[-1])),
               hold=iq[-50:].mean(0).reshape(4, 3), rms=np.sqrt((iq ** 2).mean(0)).reshape(4, 3), T=plan.T,
               ok=bool(z[-1] > 0.36 and abs(rp[-1][0]) < 6 and abs(rp[-1][1]) < 6 and other[-1] < 1))
    if name:
        np.savez_compressed(os.path.join(RUNS, name + '.npz'), t=t, iq=iq, q=rec.arr('q'), tgt=rec.arr('tgt'), qpos=np.array(rec.qpos), z=z, rpy=rp,
                            feet=rec.arr('feet'), other=other, com=rec.arr('com'), settle=settle,
                            seg=np.array([(a, b) for a, b, *_ in plan.seg]), segname=np.array([x[-1] for x in plan.seg]))
    if verbose:
        print('  [%s] %s  T %.1f s  μ足 %.1f  高さ %.0f mm  傾き最大 roll %.1f pitch %.1f  終わり roll %.1f pitch %.1f yaw %.1f' % (
            name, '立てた' if res['ok'] else '×', plan.T, mu_foot, z[-1] * 1000 - 22.5, *res['rpy_max'], *res['rpy_end']))
        for i, l in enumerate(S.LEGS):
            print('     %s 最大 ボディ %.1f 股 %.1f 膝 %.1f A ｜立って持つ %.1f %.1f %.1f ｜ずれ %.1f %.1f %.1f°' % (l, *pk[i], *res['hold'][i], *res['err'][i]))
        print('     足以外が床に着いている最後 %.1f s（開始 %.1f s から）  上限に張り付き %.2f s  自分に当たり %s' % (
            res['body_contact_last'], settle, res['sat'], {k: round(float(v)) for k, v in res['selfhit'].items() if v > 5}))
    return res, rec


def plan_straight(T=4.0, dx=0.0, h=STAND_H):
    f = feet_now()
    p = Plan([0, 0, Z_LIE], [0, 0, 0], f)
    p.go(T, pos=[dx, 0, h + S.R_FOOT], name='まっすぐ上げる')
    return p


def plan_off_straight(T=5.0, dx=0.0, h=STAND_H):
    f, z, q = off_feet()
    f = {l: np.array([f[l][0], f[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    p.go(T, pos=[dx, 0, h + S.R_FOOT], name='まっすぐ上げる')
    return p


def plan_twist(t1=3.0, t2=3.0, t3=4.0, zr=0.128, dx=0.039, h=STAND_H, lift_first=0.0):
    f, z, q = off_feet()
    f = {l: np.array([f[l][0], f[l][1], S.R_FOOT]) for l in S.LEGS}
    zl = z
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    phi = np.degrees(np.arcsin((zr - zl) / 0.150))
    c = np.cos(np.radians(phi))
    yc = 0.075 - 0.075 * c
    fr = {l: np.array([f[l][0], yc - 0.075 * c - S.D_OFF, S.R_FOOT]) for l in ('FR', 'BR')}
    p.go(t1, pos=[0, yc, (zl + zr) / 2], rpy=[-phi, 0, 0], feet=fr, name='ねじって右の 2 本を垂直に')
    fl = {l: np.array([f[l][0], yc * 2 - 0.0 + 0.075 + S.D_OFF - 2 * yc, S.R_FOOT]) for l in ('FL', 'BL')}
    yr = fr['FR'][1] + 0.075 + S.D_OFF
    fl = {l: np.array([f[l][0], yr + 0.075 + S.D_OFF, S.R_FOOT]) for l in ('FL', 'BL')}
    p.go(t2, pos=[0, yr, zr], rpy=[0, 0, 0], feet=fl, name='反対へねじって左の 2 本を下に')
    p.go(t3, pos=[dx, yr, h + S.R_FOOT], name='まっすぐ上げる')
    return p


def plan_bothin(t1=3.0, t3=4.0, zr=0.128, dx=0.02, h=STAND_H):
    f, z, q = off_feet()
    f = {l: np.array([f[l][0], f[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    fi = {l: np.array([f[l][0], S.SIDE[l] * (0.075 + S.D_OFF), S.R_FOOT]) for l in S.LEGS}
    p.go(t1, pos=[0, 0, zr], feet=fi, name='左右いっしょに垂直へ')
    p.go(t3, pos=[dx, 0, h + S.R_FOOT], name='まっすぐ上げる')
    return p


def plan_step_in(t3=4.0, dx=0.039, h=STAND_H, h1=0.37, ts=0.9, tm=0.6, sway=0.045, lift=0.05):
    f, z, q = off_feet()
    f = {l: np.array([f[l][0], f[l][1], S.R_FOOT]) for l in S.LEGS}
    p = Plan([0, 0, z + 0.002], [0, 0, 0], f)
    zz = h1 + S.R_FOOT
    p.go(t3, pos=[dx, 0, zz], name='まっすぐ上げる')
    cx = dx
    for l in ('BR', 'FR', 'BL', 'FL'):
        sx = cx + (sway if l[0] == 'B' else -sway)
        sy = sway if l[1] == 'R' else -sway
        p.go(tm, pos=[sx, sy, zz], name='体を寄せる')
        tgt = np.array([S.H[l][0] + cx, S.SIDE[l] * (0.075 + S.D_OFF), S.R_FOOT])
        p.go(ts, feet={l: tgt}, lift={l: lift}, name={'BR': '右後ろ', 'FR': '右前', 'BL': '左後ろ', 'FL': '左前'}[l] + 'を踏み直す')
    p.go(1.2, pos=[cx, 0, h + S.R_FOOT], name='真ん中へ戻して立つ')
    return p


def plan_trot_in(**kw):
    f, z, q = off_feet()
    return standup.trot_in({l: f[l][:2] for l in S.LEGS}, z, **kw)


PLANS = dict(straight=lambda: plan_off_straight(5.0, 0.039), twist=plan_twist, step_in=plan_step_in, trot_in=plan_trot_in)

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    for k, f in PLANS.items():
        pl = f()
        q, w = check(pl)
        print('==', k, '関節の最高の速さ °/s', np.round(w.reshape(4, 3).max(0)).tolist())
        run(pl, name=k, start_off=True)
