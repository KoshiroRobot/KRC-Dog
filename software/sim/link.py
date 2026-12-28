import json
import socket
import struct

import numpy as np

PORT = 8812
TICK = struct.Struct('>I33d')
CMD = struct.Struct('>IIIB60d')
_LEN = struct.Struct('>IB')


def send(sock, kind, payload=b''):
    sock.sendall(_LEN.pack(len(payload) + 1, ord(kind)) + payload)


def _read(sock, n):
    buf = bytearray(n)
    v, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(v[got:], n - got)
        if not k:
            raise ConnectionError('相手が切れた')
        got += k
    return bytes(buf)


def recv(sock):
    n, kind = _LEN.unpack(_read(sock, 5))
    return chr(kind), _read(sock, n - 1)


def send_json(sock, kind, obj):
    send(sock, kind, json.dumps(obj, ensure_ascii=False).encode())


def pack_tick(seq, want, s):
    return TICK.pack(seq, *map(float, want), *map(float, s['q']), *map(float, s['gyro']), *map(float, s['acc']), *map(float, s['iq']))


def unpack_tick(b):
    v = TICK.unpack(b)
    return v[0], np.array(v[1:4]), dict(q=np.array(v[4:16]), gyro=np.array(v[16:19]), acc=np.array(v[19:22]), iq=np.array(v[22:34]))


def pack_cmd(seq, us, mpc_us, o, st):
    return CMD.pack(seq, int(us), int(mpc_us), int(bool(o['on'])), *o['tgt'], *o['tgtv'], *o['kp'], *o['kd'], *o['ff']) + json.dumps(st, ensure_ascii=False).encode()


def unpack_cmd(b):
    v = CMD.unpack(b[:CMD.size])
    a = np.array(v[4:]).reshape(5, 12)
    o = dict(tgt=a[0], tgtv=a[1], kp=a[2], kd=a[3], ff=a[4], on=bool(v[3]))
    return v[0], v[1], v[2], o, json.loads(b[CMD.size:].decode())


def connect(host, port=PORT, timeout=3.0):
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.settimeout(5.0)
    return s
