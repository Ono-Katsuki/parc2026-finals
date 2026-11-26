#!/usr/bin/env python3
"""10/31 深夜 暗記した π が手本より遅れる場所を測る(長い課題の時間切れの正体)。records/2026-10-30/r3x.md。
memE の結果(results/<dir>)と学習した手本(r3gen の起動時の置き場)を課題ごとに対にし、手先の位置で DTW(方策の終わりは手本のどこでもよい)。
方策の各 step が手本のどこに当たるかから、手本の区間ごとの「方策の step / 手本の step」(遅れの倍率)を出す。
区間: 掴み・離しの前後(手本のグリッパ指令が変わる ±GW step)/ 移動(手本の手先の速さ ≥ FAST)/ ゆっくり(それ以外)。
あわせて移動区間での行動の大きさ(並進 |a[:3]|)を方策と手本で比べる(縮み = 一様に遅い)。
  usage: r3pace.py <results の下の名前> [--cats T1|T2] [--min-len 0]
"""
import argparse, collections, glob, json
import numpy as np

P = "/home/katsuki-ono/data/parc/"
GW, FAST = 8, 0.006
ap = argparse.ArgumentParser()
ap.add_argument("res"); ap.add_argument("--cats", default="T1"); ap.add_argument("--min-len", type=int, default=0)
ap.add_argument("--pools", default="", help="手本の置き場(カンマ区切り、既定 = r3t1m の起動時と同じ)")
ap.add_argument("--per-ep", action="store_true", help="時間切れを 1 本ずつ(止まった所を手本の何割の位置で)")
a = ap.parse_args()
CATS = {"T1": ("Background Textures", "Light Conditions"),
        "T2": ("Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout")}[a.cats]
cat = {r["name"]: r["category"] for rows in json.load(open("/work/kit/work/evalcfg/tc.json")).values() for r in rows}
pools = [x for x in a.pools.split(",") if x] or (["dgte_i0", "tfill_i0", "dggv_i0"] + sorted(
    d.rsplit("/", 1)[1] for d in glob.glob(P + "r3gen/tpl*_i0") if "90" not in d and not d.rsplit("/", 1)[1].startswith(("tplcan", "tplfast"))))


def load(f):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
    return m, e, np.asarray(z["state_0"], np.float64), np.asarray(z["action_0"], np.float64)


demo = {}
for g in pools:
    for f in glob.glob(P + "r3gen/" + g + "/*.npz"):
        try:
            m, e, st, ac = load(f)
        except Exception:
            continue
        t = m["task_id"]
        if cat.get(t) not in CATS or not e.get("success") or e.get("collided") or len(st) >= 300 or int(m.get("init_off") or 0) != 0:
            continue
        demo.setdefault(t, []).append((st, ac))


def dtw_open_end(X, Y):
    """X: 方策 (n,3)、Y: 手本 (m,3)。始まりは (0,0)、方策の終わりは手本のどこでもよい。方策の step ごとの手本の位置を返す。"""
    n, m = len(X), len(Y)
    C = np.linalg.norm(X[:, None] - Y[None], axis=-1)
    D = np.full((n, m), np.inf); D[0, 0] = C[0, 0]
    for j in range(1, m):
        D[0, j] = D[0, j - 1] + C[0, j]
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + C[i, 0]
        for j in range(1, m):
            D[i, j] = C[i, j] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    j = int(np.argmin(D[n - 1] / (n + np.arange(1, m + 1)))); i = n - 1
    jm = np.zeros(n, int); jm[i] = j
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
            if k == 0:
                i -= 1; j -= 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
        jm[i] = max(jm[i], j) if jm[i] else j
    return np.maximum.accumulate(jm)


agg = {k: collections.Counter() for k in ("ok", "to")}   # 区間ごとの 方策 step・手本 step
amag = {k: [[], []] for k in ("ok", "to")}               # 移動区間の |a[:3]| 方策 / 手本
stall = {k: collections.Counter() for k in ("ok", "to")}  # 10 step 以上 手本が進まない所の区間
reach = []; nrow = collections.Counter()
for f in glob.glob(P + "results/" + a.res + "/*.npz"):
    try:
        m, e, st, ac = load(f)
    except Exception:
        continue
    t = m["task_id"]
    if t not in demo or len(demo[t]) != 1:
        continue
    dst, dac = demo[t][0]
    if len(dst) < a.min_len:
        continue
    ok = bool(e.get("success")) and not e.get("collided")
    if not ok and not int(e.get("steps") or 0) >= 300:
        continue   # 衝突は別の話
    k = "ok" if ok else "to"; nrow[k] += 1
    jm = dtw_open_end(st[:, :3], dst[:, :3])
    g = np.sign(dac[:, 6]); sw = np.where(np.diff(g) != 0)[0] + 1
    sp = np.r_[np.linalg.norm(np.diff(dst[:, :3], axis=0), axis=1), 0.0]
    lab = np.where(sp >= FAST, "移動", "ゆっくり").astype(object)
    for s in sw:
        lab[max(0, s - GW):s + GW] = "掴み・離し"
    for i in range(len(jm)):
        agg[k][("方策", lab[jm[i]])] += 1
    for j in range(int(jm[-1]) + 1):
        agg[k][("手本", lab[j])] += 1
    for i in range(len(jm)):
        if lab[jm[i]] == "移動" and i < len(ac):
            amag[k][0].append(np.linalg.norm(ac[i, :3])); amag[k][1].append(np.linalg.norm(dac[jm[i], :3]))
    run = 1
    for i in range(1, len(jm)):
        run = run + 1 if jm[i] - jm[i - 1] == 0 else 1
        if run == 10:
            stall[k][lab[jm[i]]] += 1
    if k == "to":
        reach.append((jm[-1] + 1) / len(dst))
        if a.per_ep:
            st_at, run = [], 1
            for i in range(1, len(jm)):
                run = run + 1 if jm[i] - jm[i - 1] == 0 else 1
                if run == 10:
                    st_at.append(f"{jm[i] / len(dst):.2f}{lab[jm[i]][0]}")
            gsw = ",".join(f"{s_ / len(dst):.2f}" for s_ in sw)
            pg = np.sign(ac[:, 6]); psw = ",".join(f"{s_}" for s_ in (np.where(np.diff(pg) != 0)[0] + 1))
            print(f"  {t[:44]:44s} 手本 {len(dst)} 到達 {(jm[-1] + 1) / len(dst):.2f} 止まり {' '.join(st_at)} | 手本の開閉 {gsw} | 方策の開閉 step {psw} | 終わりの距離 {np.linalg.norm(st[-1, :3] - dst[jm[-1], :3]) * 100:.1f}cm")
for k, nm in (("ok", "成功"), ("to", "時間切れ")):
    print(f"== {nm} {nrow[k]} 本")
    for L in ("移動", "ゆっくり", "掴み・離し"):
        pa, de = agg[k][("方策", L)], agg[k][("手本", L)]
        print(f"   {L}: 方策 {pa} step / 手本 {de} step = ×{pa / max(de, 1):.2f}")
    pa = sum(v for (w, _), v in agg[k].items() if w == "方策"); de = sum(v for (w, _), v in agg[k].items() if w == "手本")
    print(f"   全体: ×{pa / max(de, 1):.2f}  10 step 以上止まる所(手本の区間別): {dict(stall[k])}")
    if amag[k][0]:
        print(f"   移動区間の並進 |a| 中央 方策 {np.median(amag[k][0]):.3f} / 手本 {np.median(amag[k][1]):.3f}")
if reach:
    print(f"時間切れの到達(手本の何割まで): 中央 {np.median(reach):.2f}・25% {np.percentile(reach, 25):.2f}・75% {np.percentile(reach, 75):.2f}")
