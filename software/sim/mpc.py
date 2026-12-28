import json
import math
import multiprocessing as mp
import os
import time

import numpy as np
import osqp
import scipy.linalg as sl
import scipy.sparse as sp

import simlib as S

DT_MPC, HORIZON = 0.03, 10
Q = np.array([0.25, 0.25, 10, 2, 2, 50, 0, 0, 0.3, 0.2, 0.2, 0.1, 0.0])
ALPHA = 1e-6
MU, FMIN, FMAX = 0.6, 0.0, 160.0
LAT = 2
BETA = 2e-5


PROPS = os.path.join(S.OUT, 'body_props.json')


def load_props():
    if not os.path.exists(PROPS) or (os.path.exists(S.XML) and os.path.getmtime(PROPS) < os.path.getmtime(S.XML)):
        import mujoco
        json.dump(body_props(mujoco.MjModel.from_xml_path(S.XML)), open(PROPS, 'w'))
    return json.load(open(PROPS))


def body_props(model):
    fr = model.geom_friction.copy()
    dog = S.Dog(model=model)
    dog.set_pose(np.tile([0, -36.87, float(S.tin_of(73.74))], 4), 0.4235)
    d = dog.d
    m = float(model.body_mass[1:].sum())
    c = (model.body_mass[1:, None] * d.xipos[1:]).sum(0) / m
    I = np.zeros((3, 3))
    for b in range(1, model.nbody):
        R = d.ximat[b].reshape(3, 3)
        Ib = R @ np.diag(model.body_inertia[b]) @ R.T
        r = d.xipos[b] - c
        I += Ib + model.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    Rb = d.xmat[1].reshape(3, 3)
    model.geom_friction[:] = fr
    return dict(m=m, c=(Rb.T @ (c - d.xpos[1])).tolist(), I=(Rb.T @ I @ Rb).tolist())


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class MPC:
    def __init__(self, props):
        self.m, self.c_off, self.I_body = float(props['m']), np.array(props['c'], float), np.array(props['I'], float)
        self.f = np.zeros((4, 3))
        self.mu = MU
        self.prob = None

    def solve(self, x0, xref, r_feet, contact, yaw, G=None):
        N, n, k = HORIZON, 13, 12
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        Iw_inv = np.linalg.inv(Rz @ self.I_body @ Rz.T)
        A = np.zeros((n, n))
        A[0:3, 6:9] = Rz.T
        A[3:6, 9:12] = np.eye(3)
        A[11, 12] = 1.0
        B = np.zeros((n, k))
        for i in range(4):
            B[6:9, i * 3:i * 3 + 3] = Iw_inv @ skew(r_feet[i])
            B[9:12, i * 3:i * 3 + 3] = np.eye(3) / self.m
        M = sl.expm(np.block([[A, B], [np.zeros((k, n + k))]]) * DT_MPC)
        Ad, Bd = M[:n, :n], M[:n, n:]
        P = [np.eye(n)]
        for _ in range(N):
            P.append(Ad @ P[-1])
        Aqp = np.vstack(P[1:])
        Bqp = np.zeros((n * N, k * N))
        for r in range(N):
            for c in range(r + 1):
                Bqp[r * n:(r + 1) * n, c * k:(c + 1) * k] = P[r - c] @ Bd
        L = np.tile(Q, N)
        H = 2 * (Bqp.T @ (L[:, None] * Bqp) + ALPHA * np.eye(k * N))
        if G is not None and BETA:
            for s_ in range(N):
                for i in range(4):
                    j = s_ * k + i * 3
                    H[j:j + 3, j:j + 3] += 2 * BETA * G[i].T @ G[i]
        g = 2 * Bqp.T @ (L * (Aqp @ x0 - xref.ravel()))
        lo, hi = np.zeros((N, 4, 5)), np.zeros((N, 4, 5))
        lo[..., :4], lo[..., 4], hi[..., 4] = -np.inf, FMIN * contact, FMAX * contact
        lo, hi = lo.ravel(), hi.ravel()
        if self.prob is None:
            self.Pm = sp.csc_matrix(np.triu(np.ones_like(H)))
            self.Pi = (self.Pm.indices, np.repeat(np.arange(H.shape[1]), np.diff(self.Pm.indptr)))
            self.prob = osqp.OSQP()
            rows = []
            for s_ in range(N):
                for i in range(4):
                    j = s_ * k + i * 3
                    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        r = np.zeros(k * N)
                        r[j], r[j + 1], r[j + 2] = a, b, -self.mu
                        rows.append(r)
                    r = np.zeros(k * N)
                    r[j + 2] = 1
                    rows.append(r)
            self.prob.setup(sp.csc_matrix((H[self.Pi], self.Pm.indices, self.Pm.indptr), shape=H.shape), g, sp.csc_matrix(np.array(rows)),
                            lo, hi, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polishing=False, warm_starting=True)
        else:
            self.prob.update(Px=H[self.Pi], q=g, l=lo, u=hi)
        res = self.prob.solve()
        if res.x is None or not np.isfinite(res.x).all():
            return self.f
        self.f = res.x[:12].reshape(4, 3)
        return self.f


def jacobian(l, q3):
    def p(q):
        b, h, ti = np.degrees(q)
        return S.fk(l, b, h, float(S.tout_of(ti)))
    q3 = np.radians(q3)
    J = np.zeros((3, 3))
    e = 1e-4
    for j in range(3):
        dq = np.zeros(3)
        dq[j] = e
        J[:, j] = (p(q3 + dq) - p(q3 - dq)) / (2 * e)
    return J


def torque_map(l, q3, R):
    return -jacobian(l, q3).T @ R.T


def joint_torque(l, q3, f_world, R):
    return jacobian(l, q3).T @ (-R.T @ f_world)


class Inline:
    def __init__(self, props, lat=None):
        self.mpc, self.out, self.late, self.lat = MPC(props), None, 0, LAT if lat is None else lat

    def submit(self, *a):
        self.out = [self.lat, self.mpc.solve(*a).copy()]

    def poll(self):
        if self.out is None:
            return None
        self.out[0] -= 1
        if self.out[0] > 0:
            return None
        o, self.out = self.out[1], None
        return o

    def drain(self):
        self.out = None

    def close(self):
        pass


def _serve(conn, props):
    mpc = MPC(props)
    while True:
        a = conn.recv()
        if a is None:
            return
        t0 = time.perf_counter()
        f = mpc.solve(*a).copy()
        conn.send((f, time.perf_counter() - t0))


class Worker:
    def __init__(self, props, block=False, cpu=None, lat=None):
        self.lat, self.wait = LAT if lat is None else lat, 0
        self.a, b = mp.Pipe()
        self.p = mp.Process(target=_serve, args=(b, props), daemon=True)
        self.p.start()
        self.cpu = cpu
        if cpu is not None and hasattr(os, 'sched_setaffinity'):
            os.sched_setaffinity(self.p.pid, {cpu})
        self.block, self.busy, self.late, self.solve_t, self.age = block, False, 0, [], []

    def submit(self, *a):
        if self.busy:
            if not self.block:
                self.late += 1
                return
            self.wait = 0
            self.poll()
        self.a.send(a)
        self.busy, self.t_sub, self.wait = True, time.perf_counter(), self.lat

    def poll(self):
        self.wait -= 1
        if self.busy and ((self.block and self.wait <= 0) or (not self.block and self.a.poll())):
            f, dt = self.a.recv()
            self.busy = False
            self.solve_t.append(dt)
            self.age.append(time.perf_counter() - self.t_sub)
            return f
        return None

    def drain(self):
        if self.busy:
            self.a.recv()
            self.busy = False

    def close(self):
        try:
            self.drain()
            self.a.send(None)
        except (OSError, EOFError):
            pass
        self.p.join(1)
