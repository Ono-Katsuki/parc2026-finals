"""★ 10/05 人手デモの記録(hphase/<stem>.npz)を区間に分ける。
区間 = 1 つの「動かす相手」を扱うまとまり:
  grasp : グリッパ指令が閉 → 開 の間に、ある物が持ち上がって動く(掴んで運ぶ)。相手 = その物、行き先 = 達成した述語の第 2 引数
  joint : 関節(引き出し・扉・つまみ)が動く。相手 = その関節を持つ固定物
  push  : グリッパが開のまま(または掴まずに)物が動く
各区間に、動き始め・動き終わり・前後の余白と、相手の座標で表した手先の軌道を持たせる。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def load(stem, root):
    z = np.load(Path(root) / f"{stem}.npz", allow_pickle=True)
    m = json.loads(str(z["meta"]))
    eps = {}
    for k in z.files:
        if k == "meta":
            continue
        key, i = k.rsplit("_", 1)
        eps.setdefault(int(i), {})[key] = z[k]
    return m, eps


def runs(mask):
    """真の連続区間 [(s, e)] (e は含まない)。"""
    out, s = [], None
    for t, v in enumerate(mask):
        if v and s is None:
            s = t
        if not v and s is not None:
            out.append((s, t)); s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def segment(ep, goal, mv_obj=0.01, mv_joint=0.02):
    """1 本のデモを区間に分ける。戻り値: [{kind, key, t0, t1, ...}] を時間順に。"""
    act = ep["act"]; T = len(ep["eef"])
    closed = np.concatenate([act[:, 6] > 0, [act[-1, 6] > 0]]) if len(act) else np.zeros(T, bool)
    names = [str(x) for x in ep["names"]]; obj = ep["obj"]
    segs = []
    # 掴み: 閉の区間ごとに、最も持ち上がった物
    for s, e in runs(closed):
        if e - s < 3:
            continue
        lift = obj[s:e + 1, :, 2] - obj[s, :, 2] if len(names) else np.zeros((1, 0))
        disp = np.linalg.norm(obj[min(e, T - 1)] - obj[s], axis=1) if len(names) else np.zeros(0)
        if len(names) and float(lift.max()) > 0.02:
            j = int(np.argmax(lift.max(0)))
            segs.append({"kind": "grasp", "key": names[j], "t0": s, "t1": e, "disp": float(disp[j])})
        else:
            segs.append({"kind": "closed", "key": None, "t0": s, "t1": e})
    # 関節: 値の変化の区間
    js = ep["joints"]; jn = [str(x) for x in ep["jnames"]]; jd = [int(x) for x in ep["jdims"]]
    off = 0
    for name, dd in zip(jn, jd):
        v = js[:, off:off + dd]; off += dd
        dv = np.abs(np.diff(v, axis=0)).max(1) if len(v) > 1 else np.zeros(0)
        mov = np.concatenate([[False], dv > 1e-3])
        tot = float(np.abs(v[-1] - v[0]).max()) if len(v) else 0.0
        if tot < mv_joint:
            continue
        rr = [r for r in runs(mov) if r[1] - r[0] >= 2]
        if rr:
            segs.append({"kind": "joint", "key": name, "t0": rr[0][0], "t1": rr[-1][1], "delta": float((v[-1] - v[0]).max() if (v[-1]-v[0]).max() > -(v[-1]-v[0]).min() else (v[-1]-v[0]).min())})
    # 押す: 開のまま動いた物(掴みの区間に入らない動き)
    if len(names):
        step = np.linalg.norm(np.diff(obj, axis=0), axis=2)   # (T-1, n)
        for j, nm in enumerate(names):
            mov = np.concatenate([[False], (step[:, j] > 1e-3) & ~closed[1:]])
            rr = [r for r in runs(mov) if r[1] - r[0] >= 5]
            tot = float(np.linalg.norm(obj[-1, j] - obj[0, j]))
            if rr and tot > mv_obj and not any(sg["kind"] == "grasp" and sg["key"] == nm for sg in segs):
                segs.append({"kind": "push", "key": nm, "t0": rr[0][0], "t1": rr[-1][1], "disp": tot})
    segs.sort(key=lambda s: s["t0"])
    # 述語が真になった時刻(最後に偽 → 真になった時)
    P = np.asarray(ep["pred"], bool)
    ach = []
    for gi in range(P.shape[1] if P.ndim == 2 else 0):
        col = P[:, gi]
        t = int(np.nonzero(col)[0][-1]) if col.any() else -1
        while t > 0 and col[t - 1]:
            t -= 1
        ach.append(t)
    return segs, ach
