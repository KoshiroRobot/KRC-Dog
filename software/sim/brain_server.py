import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import brain
import link
import mpc as M

IDLE_EXIT = 120.0
CPU_MAIN, CPU_MPC = 2, 3


def pin():
    if hasattr(os, 'sched_setaffinity') and (os.cpu_count() or 1) >= 4:
        os.sched_setaffinity(0, {CPU_MAIN})
        return CPU_MPC
    return None


def worker(props, block):
    return M.Worker(props, block=block, cpu=pin())


def serve(port=link.PORT):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', port))
    srv.listen(1)
    srv.settimeout(IDLE_EXIT)
    print('待っています', port, flush=True)
    b = None
    while True:
        try:
            c, addr = srv.accept()
        except socket.timeout:
            print('だれもつながらないので終わります', flush=True)
            break
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c.settimeout(None)
        print('つながった', addr, flush=True)
        try:
            while True:
                kind, body = link.recv(c)
                if kind == 'T':
                    t0 = time.perf_counter()
                    seq, want, sens = link.unpack_tick(body)
                    o = b.tick(sens, want)
                    us = (time.perf_counter() - t0) * 1e6
                    st = b.solver.solve_t
                    mus = st[-1] * 1e6 if st else 0
                    st.clear()
                    link.send(c, 'C', link.pack_cmd(seq, us, mus, o, b.status()))
                elif kind == 'H':
                    q = json.loads(body)
                    if b:
                        b.solver.close()
                    b = brain.Brain(q['props'], q['kp'], q['kd'], solver=worker(q['props'], True), bal=q['bal'])
                    link.send_json(c, 'A', dict(ok=True, st=b.status()))
                elif kind == 'E':
                    ok = b.event(json.loads(body))
                    link.send_json(c, 'A', dict(ok=ok, st=b.status()))
        except (ConnectionError, OSError) as x:
            print('切れた', x, flush=True)
        c.close()
    if b:
        b.solver.close()


def replay(path, rt=False):
    r = dict(np.load(path, allow_pickle=True))
    props = json.loads(str(r['props']))
    b = brain.Brain(props, solver=worker(props, not rt))
    ev = {int(k): e for k, e in json.loads(str(r['events']))}
    n = len(r['q'])
    out = np.zeros((n, 5, 12))
    comp, start = np.zeros(n), np.zeros(n)
    late0 = 0
    t_next = time.perf_counter() + 0.05
    for k in range(n):
        if rt:
            while True:
                d = t_next - time.perf_counter()
                if d <= 0:
                    break
                if d > 0.0003:
                    time.sleep(d - 0.0003)
            start[k] = time.perf_counter() - t_next
            t_next += brain.DT
        t0 = time.perf_counter()
        for e in ev.get(k, []):
            b.event(e)
        o = b.tick(dict(q=r['q'][k], gyro=r['gyro'][k], acc=r['acc'][k]), r['want'][k])
        comp[k] = time.perf_counter() - t0
        out[k] = [o['tgt'], o['tgtv'], o['kp'], o['kd'], o['ff']]
        if k == 0:
            late0 = b.solver.late
    st, age = np.array(b.solver.solve_t), np.array(b.solver.age)
    b.solver.close()
    tag = 'rt' if rt else 'replay'
    np.savez_compressed(os.path.join(os.path.dirname(path), f'pi_{tag}.npz'), out=out, comp=comp, start=start, solve=st, age=age)
    pct = lambda x, p: float(np.percentile(x, p)) * 1e3
    print(json.dumps(dict(n=n, comp_ms=[pct(comp, 50), pct(comp, 99), float(comp.max()) * 1e3],
                          start_late_ms=[pct(start, 50), pct(start, 99), float(start.max()) * 1e3] if rt else None,
                          mpc_ms=[pct(st, 50), pct(st, 99), float(st.max()) * 1e3] if len(st) else None,
                          mpc_age_ms=[pct(age, 50), pct(age, 99), float(age.max()) * 1e3] if len(age) else None,
                          mpc_late=b.solver.late - late0, over_5ms=int((comp > brain.DT).sum()))), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a:
        serve()
    elif a[0] in ('replay', 'rt'):
        replay(a[1], rt=a[0] == 'rt')
