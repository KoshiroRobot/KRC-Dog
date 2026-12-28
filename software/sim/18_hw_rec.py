import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilink

DST = os.path.join(HERE, '..', 'data', 'rec', 'dog')
LEG = ['右前', '左前', '左後ろ', '右後ろ']
JN = ['ボディ', '股', '膝']


def remote():
    code, out = pilink.ssh('ls -1 ~/krcdog/rec/ 2>/dev/null')
    return sorted(x for x in out.split() if x.endswith('.npz'))


def get():
    os.makedirs(DST, exist_ok=True)
    new = [n for n in remote() if n.endswith('.npz') and not os.path.exists(os.path.join(DST, n))]
    for n in new:
        r = subprocess.run(pilink.SSH + ['cat ~/krcdog/rec/' + n], capture_output=True, timeout=60)
        if r.returncode == 0 and r.stdout:
            tmp = os.path.join(DST, n + '.part')
            open(tmp, 'wb').write(r.stdout)
            os.replace(tmp, os.path.join(DST, n))
    return new


def show(name=None, step=0.2):
    get()
    files = sorted(x for x in os.listdir(DST) if x.endswith('.npz'))
    if not files:
        print('記録がありません')
        return
    name = name or files[-1]
    r = np.load(os.path.join(DST, name))
    t = r['t'] - r['t'][0]
    lag, iq = r['tgt'] - r['q'], np.abs(r['iq'])
    on = r['armed']
    imax = r['imax'] if 'imax' in r else np.full(12, 7.4)
    print('== %s　%.1f s・%d 行　メモ：%s %s　原点：%s' % (name, t[-1], len(t), str(r['note']), str(r['why']), str(r['origin'])))
    if 'walk' in r and (np.char.startswith(r['mode'].astype(str), 't')).any():
        w, tr = r['walk'], np.char.startswith(r['mode'].astype(str), 't')
        print('歩いた %.1f s　指令の最大 前 %.2f・後ろ %.2f・横 %.2f m/s・旋回 %.2f rad/s　胴体の高さ %.0f〜%.0f mm・足の位置 %.1f〜%.1f mm　歩いている間の電流 RMS A（ボディ・股・膝の最大）%s'
              % (tr.sum() * float(np.median(np.diff(t))), max(0.0, float(w[tr, 0].max())), max(0.0, float(-w[tr, 0].min())), np.abs(w[tr, 1]).max(), np.abs(w[tr, 2]).max(), w[tr, 3].min() * 1000, w[tr, 3].max() * 1000,
                 w[tr, 4].min() * 1000, w[tr, 4].max() * 1000, np.round(np.sqrt((iq[tr] ** 2).mean(0)).reshape(4, 3).max(0), 1).tolist()))
    print('| 関節 | 遅れの最大 °（その時刻 s） | 電流の最大 A | 上限の 95 % 以上だった時間 s | 始めの角 ° → 終わりの角 ° | 通電中にいちばん動いた先 ° |')
    print('|---|---|---|---|---|---|')
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    for i in range(12):
        k = int(np.argmax(np.abs(lag[:, i]) * on))
        far = r['q'][on, i][np.argmax(np.abs(r['q'][on, i] - r['q'][0, i]))] if on.any() else r['q'][0, i]
        print('| %s %s | %+.1f（%.2f） | %.1f | %.2f | %+.1f → %+.1f | %+.1f |' % (LEG[i // 3], JN[i % 3], lag[k, i], t[k], iq[:, i].max(),
              float((iq[:, i] >= 0.95 * imax[i]).sum() * dt), r['q'][0, i], r['q'][-1, i], far))
    print()
    print('時刻 s | 状態 | Kp | ' + ' | '.join('%s 遅れ°/電流A（ボディ・股・膝）' % l for l in LEG))
    nxt = 0.0
    for k in range(len(t)):
        if t[k] + 1e-9 < nxt:
            continue
        nxt += step
        print('%5.2f | %s | %4.1f | ' % (t[k], str(r['mode'][k]), r['kp'][k]) + ' | '.join(' '.join('%+5.1f/%3.1f' % (lag[k, l * 3 + j], iq[k, l * 3 + j]) for j in range(3)) for l in range(4)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    a = sys.argv[1:]
    what = a[0] if a else 'show'
    if what == 'list':
        print('\n'.join(remote()) or '記録がありません')
    elif what == 'get':
        print('持ってきた：', get() or 'なし（もう全部ある）')
    else:
        show(a[1] if len(a) > 1 else None)
