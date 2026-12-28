import json
import os
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilink

PORT = 8813
LOG = '/tmp/krcdog_hw.log'


class HwLink:
    def __init__(self, host, port=PORT, proc=None):
        self.sock = socket.create_connection((host, port), timeout=3.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(2.0)
        self.proc = proc
        self.state, self.t, self.open, self.lock = None, 0.0, True, threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._beat, daemon=True).start()

    def _read(self):
        buf = b''
        try:
            while self.open:
                x = self.sock.recv(65536)
                if not x:
                    break
                buf += x
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    try:
                        self.state, self.t = json.loads(line), time.time()
                    except ValueError:
                        pass
        except OSError:
            pass
        self.open = False

    def _beat(self):
        while self.open:
            self._put({'hb': 1})
            time.sleep(0.3)

    def _put(self, obj):
        try:
            with self.lock:
                self.sock.sendall((json.dumps(obj) + '\n').encode())
            return True
        except OSError:
            self.open = False
            return False

    def send(self, what, lead=None):
        return self._put({'do': what} if lead is None else {'do': what, 'lead': float(lead)})

    def vel(self, v):
        return self._put({'vel': [float(x) for x in v]})

    def pose(self, h, dx, dy=None, sy=None, df=None, lift=None, spd=None):
        v = [float(h), float(dx)] + ([] if dy is None else [float(dy)])
        if dy is not None and sy is not None:
            v.append(float(sy))
            if df is not None:
                v.append(float(df))
                if lift is not None and spd is not None:
                    v += [float(lift), float(spd)]
        return self._put({'pose': v})

    def gff(self, g):
        return self._put({'gff': float(g)})

    def soft(self, s):
        return self._put({'soft': None if s is None else [float(s[0]), float(s[1])]})

    def gset(self, s):
        return self._put({'gset': [None if s[0] is None else float(s[0]), float(s[1]), float(s[2])]})

    def kp(self, k):
        return self._put({'kp': float(k)})

    def age(self):
        return time.time() - self.t if self.t else 1e9

    def wait_state(self, secs=5.0):
        t = time.time()
        while self.state is None and time.time() - t < secs and self.open:
            time.sleep(0.05)
        return self.state

    def close(self):
        self.open = False
        try:
            self.sock.close()
        except OSError:
            pass
        if self.proc is not None:
            self.proc.terminate()


def listening(host, port=PORT, timeout=1.0):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def stop_pi():
    pilink.ssh("pkill -f '[s]im/dog_hw.py' || true")


def open_hw(log=print, sim=False, port=PORT):
    if sim:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, os.path.join(HERE, 'dog_hw.py'), '--sim', '--port', str(port)], cwd=HERE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = time.time()
        while not listening('127.0.0.1', port, 0.3):
            if time.time() - t > 30 or p.poll() is not None:
                p.terminate()
                raise RuntimeError('この PC の受け口（dog_hw.py --sim）が立ち上がりません')
            time.sleep(0.2)
        return HwLink('127.0.0.1', port, proc=p)
    host = pilink.PI_IP
    pilink.deploy(log)
    old = HwLink(host) if listening(host) else None
    st = old.wait_state(3.0) if old else None
    if old is not None and st and st['hw'].get('ver') == pilink.code_hash():
        return old
    if old is not None:
        old.close()
        if st and st['hw']['armed']:
            raise RuntimeError('ラズパイの受け口が通電中なので、新しいコードに入れ替えられません（切ってからつなぎ直す）')
        stop_pi()
        time.sleep(0.5)
    if not listening(host):
        log('ラズパイで実機の受け口を立ち上げています')
        pilink.ssh(f'cd ~/{pilink.DIR} && setsid -f venv/bin/python sim/dog_hw.py > {LOG} 2>&1 < /dev/null', timeout=20)
        t = time.time()
        while not listening(host):
            if time.time() - t > 20:
                code, o = pilink.ssh(f'tail -20 {LOG}')
                raise RuntimeError('ラズパイの実機の受け口が立ち上がりません：' + o[-500:])
            time.sleep(0.3)
    return HwLink(host)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what == 'stop':
        stop_pi()
        print('止めた')
    else:
        print('使い方：python hwlink.py stop（ラズパイの実機の受け口を止める）')
