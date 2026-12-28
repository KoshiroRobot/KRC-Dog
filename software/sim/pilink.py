import hashlib
import io
import os
import socket
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import link

PI_IP = os.environ.get('KRC_PI', 'raspberrypi.local')
PI = os.environ.get('KRC_PI_USER', 'pi') + '@' + PI_IP
DIR = 'krcdog'
BOOT_WAIT = 90.0
FILES = [('sim/' + f, os.path.join(HERE, f)) for f in ('simlib.py', 'gait.py', 'mpc.py', 'balance.py', 'standup.py', 'calib.py', 'brain.py', 'link.py', 'brain_server.py', 'dog_hw.py', 'hw_config.json', 'gait_fb.py', 'gait_walk.py', 'comcal.py', 'comcal_bisect.py', 'gait_mit.py', 'gait_guard.py', 'gait_fb_params.json', 'gait_walk_params.json', 'gait_show.py', 'gait_dance.py', 'dance_plan.json')]
FILES += [('sim/out/model_info.json', os.path.join(HERE, 'out', 'model_info.json')), ('sim/out/body_props.json', os.path.join(HERE, 'out', 'body_props.json')),
          ('opt/knee_table.json', os.path.join(HERE, '..', 'opt', 'knee_table.json'))]
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', PI]


def ssh(cmd, data=None, timeout=60):
    r = subprocess.run(SSH + [cmd], input=data, capture_output=True, timeout=timeout)
    return r.returncode, r.stdout.decode('utf-8', 'replace') + r.stderr.decode('utf-8', 'replace')


def code_hash():
    h = hashlib.sha1()
    for name, path in FILES:
        h.update(name.encode() + open(path, 'rb').read())
    return h.hexdigest()


def deploy(log=print):
    import mpc
    mpc.load_props()
    h = code_hash()
    t0 = time.time()
    while True:
        code, out = ssh(f'cat ~/{DIR}/.hash 2>/dev/null; test -x ~/{DIR}/venv/bin/python && echo VENV')
        if code != 255:
            break
        if 'Permission denied' in out:
            raise RuntimeError('ラズパイに入れません（SSH の鍵）：' + out.strip()[-200:])
        if time.time() - t0 > BOOT_WAIT:
            raise RuntimeError('ラズパイが応えません（電源と Wi-Fi を見てから、もう一度押す）')
        log('ラズパイの起動を待っています（電源を入れてから 1 分ほど）')
        time.sleep(2.0)
    if h in out and 'VENV' in out:
        return False
    if 'VENV' not in out:
        log('ラズパイに venv（osqp）を作っています（初回だけ・1 分ほど）')
        code, o = ssh(f'mkdir -p ~/{DIR} && cd ~/{DIR} && python3 -m venv --system-site-packages venv && venv/bin/pip install -q osqp && venv/bin/python -c "import osqp, scipy, numpy"', timeout=600)
        if code:
            raise RuntimeError('venv を作れませんでした：' + o[-400:])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as t:
        for name, path in FILES:
            t.add(path, arcname=name)
        b = h.encode()
        ti = tarfile.TarInfo('.hash')
        ti.size = len(b)
        t.addfile(ti, io.BytesIO(b))
    code, o = ssh(f'mkdir -p ~/{DIR} && tar xf - -C ~/{DIR}', data=buf.getvalue())
    if code:
        raise RuntimeError('送れませんでした：' + o[-400:])
    stop()
    log('ラズパイへ頭のコードを送りました')
    return True


def ready(log=print):
    t0 = time.time()
    while True:
        code, out = ssh("pgrep -af '[s]im/dog_hw.py' || true")
        if code != 255:
            break
        if time.time() - t0 > BOOT_WAIT:
            log('ラズパイが応えません（電源と Wi-Fi）。何も送っていません')
            return False
        log('ラズパイの起動を待っています')
        time.sleep(2.0)
    if out.strip():
        log('実機の受け口が動いているので、配りません（読むだけ）：' + out.strip()[:120])
    else:
        log('送った' if deploy(log) else '同じなので送らなかった')
    _, o = ssh(f'cd ~/{DIR} && cat .hash; echo; venv/bin/python -c "import sys; sys.path.insert(0, \'sim\'); import brain; print(\'DANCE\', sum(k.startswith(\'dance_\') for k in brain.FB_SET))"')
    same, n = code_hash() in o, 'DANCE 17' in o
    log('ラズパイの中身：手元と%s・いろんな動きのカット %s' % ('同じ' if same else '違う', '17 個そろっている' if n else '読めない：' + o.strip()[-300:]))
    return same and n


def listening(timeout=1.0):
    try:
        socket.create_connection((PI_IP, link.PORT), timeout=timeout).close()
        return True
    except OSError:
        return False


def start(wait=15.0):
    if listening():
        return True
    ssh(f'cd ~/{DIR} && setsid -f venv/bin/python sim/brain_server.py > /tmp/krcdog_brain.log 2>&1 < /dev/null', timeout=20)
    t = time.time()
    while time.time() - t < wait:
        if listening():
            return True
        time.sleep(0.3)
    return False


def stop():
    ssh("pkill -f '[s]im/brain_server.py' || true")


class RemoteBrain:
    def __init__(self, props, kp=12.0, kd=0.15, bal=True):
        self.sock = link.connect(PI_IP)
        self.seq, self.us, self.mpc_us, self.rtt = 0, 0, 0, 0.0
        link.send_json(self.sock, 'H', dict(props=props, kp=kp, kd=kd, bal=bal))
        self.st = self._ack()['st']

    def _ack(self):
        kind, body = link.recv(self.sock)
        assert kind == 'A', kind
        import json
        return json.loads(body)

    def event(self, e):
        link.send_json(self.sock, 'E', e)
        a = self._ack()
        self.st = a['st']
        return a['ok']

    def reset(self):
        self.event({'do': 'home'})

    def tick(self, sens, want=(0, 0, 0)):
        self.seq += 1
        t0 = time.perf_counter()
        link.send(self.sock, 'T', link.pack_tick(self.seq, want, sens))
        kind, body = link.recv(self.sock)
        self.rtt = time.perf_counter() - t0
        seq, self.us, mus, o, self.st = link.unpack_cmd(body)
        if mus:
            self.mpc_us = mus
        assert kind == 'C' and seq == self.seq, (kind, seq, self.seq)
        return o

    def status(self):
        return self.st

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def open_remote(props, kp, kd, bal, log=print):
    deploy(log)
    if not start():
        code, o = ssh('tail -20 /tmp/krcdog_brain.log')
        raise RuntimeError('ラズパイの受け口が立ち上がりません：' + o[-400:])
    return RemoteBrain(props, kp, kd, bal)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    what = sys.argv[1] if len(sys.argv) > 1 else 'deploy'
    if what == 'deploy':
        print('送った' if deploy() else '同じなので送らなかった')
    elif what == 'start':
        print('立ち上がった' if start() else '立ち上がらない')
    elif what == 'stop':
        stop()
        print('止めた')
    elif what == 'ready':
        sys.exit(0 if ready() else 1)
