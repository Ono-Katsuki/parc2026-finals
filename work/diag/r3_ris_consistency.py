#!/usr/bin/env python3
"""10/31 深夜 RIS の手本は基タスクの典型の経路に乗っているか(時間でなく経路の形で比べる)。記録 records/2026-10-30/r3x.md。
RIS は腕の出発点が違い寄せる区間の長さが手本ごとに違うので、時間で揃えた比べ(r3hetero2)では測れない。
d_path = 典型の経路の各点から手本の経路への最短距離の平均(手本が典型の通り道を通るか)
d_tail = 手本の後ろ 70% の各点から典型の経路への最短距離の平均(寄せた後に典型から外れないか)
典型は r3_canon_plan.py と同じ選び方(見た目の 4 カテゴリの塊の中で短く滑らか)。参考に ノイズ・カメラ の選ばれる手本も同じ物差しで。
  usage: r3_ris_consistency.py [$P]
"""
import collections, glob, json, os, sys
import numpy as np
sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import base_of_name  # noqa: E402

P = (sys.argv[1] if len(sys.argv) > 1 else "/home/katsuki-ono/data/parc").rstrip("/") + "/"
cat = {r["name"]: r["category"] for rows in json.load(open("/work/kit/work/evalcfg/tc.json")).values() for r in rows}
VIS = ("Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints")
DST = ("Robot Initial States", "Sensor Noise", "Camera Viewpoints")


def rs(p, n=40):
    t = np.linspace(0, len(p) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(p) - 1); w = (t - i)[:, None]
    return p[i] * (1 - w) + p[j] * w


best = {}; vis = collections.defaultdict(list)
for d in sorted(glob.glob(P + "r3gen/*")):
    dn = os.path.basename(d)
    if dn in ("_smooth_src", "evr1gv_i0") or dn.startswith("tplcan") or "90" in dn or dn.endswith("sel") or dn.startswith("tchr") or dn == "dgte_t1m200":
        continue
    for f in glob.glob(d + "/*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        t = m["task_id"]; c = cat.get(t)
        if c is None or int(m.get("init_off") or 0) != 0 or not e.get("success") or e.get("collided"):
            continue
        s = np.asarray(z["state_0"], np.float64)
        if len(s) >= 300 or len(s) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(s[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        rec = (rs(s[:, :3]), len(s), ej, dn, s[:, :3])
        if c in VIS:
            vis[base_of_name(t)].append(rec)
        if c in DST:
            k = (0 if dn.startswith("ppds") else 1, ej)
            if t not in best or k < best[t][0]:
                best[t] = (k, rec)
med = {}
for b, xs in vis.items():
    A = np.stack([r[0] for r in xs]); D = np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1)
    dense = (D < 0.015).sum(1) >= max(5, 0.15 * len(xs))
    sc = np.array([r[1] for r in xs]) + 10 * D.mean(1) * 100 + 5 * np.array([r[2] for r in xs]); sc[~dense] = np.inf
    med[b] = xs[int(sc.argmin())] if np.isfinite(sc).any() else xs[int(D.sum(1).argmin())]
out = collections.defaultdict(list)
for t, (_, r) in best.items():
    b = base_of_name(t)
    if b not in med:
        continue
    cp = med[b][4][::2]; dp = r[4][::2]
    M = np.linalg.norm(cp[:, None] - dp[None], axis=-1)
    d_path = float(M.min(1).mean()) * 100
    tail = M[:, int(0.3 * M.shape[1]):]
    d_tail = float(tail.min(0).mean()) * 100
    out[cat[t]].append((d_path, d_tail, r[1], med[b][1], r[3], t))
for c in DST:
    xs = out[c]
    dp = np.array([x[0] for x in xs]); dt = np.array([x[1] for x in xs]); ln = np.array([x[2] for x in xs]); lc = np.array([x[3] for x in xs])
    src = collections.Counter(x[4] for x in xs)
    print(f"{c}: {len(xs)} 課題・d_path 中央 {np.median(dp):.1f}cm(4cm 以上 {int((dp >= 4).sum())})・d_tail 中央 {np.median(dt):.1f}cm(4cm 以上 {int((dt >= 4).sum())})"
          f"・長さ 中央 {np.median(ln):.0f}(典型 {np.median(lc):.0f}、典型より 40 step 以上長い {int((ln - lc >= 40).sum())})")
    print(f"   作り手 {dict(src.most_common(8))}")
    if c == "Robot Initial States":
        for s_, n in src.most_common(6):
            ys = [x for x in xs if x[4] == s_]
            print(f"   {s_:12s} {len(ys):4d}: d_tail 中央 {np.median([y[1] for y in ys]):.1f}cm・4cm 以上 {sum(y[1] >= 4 for y in ys)}・長さ 中央 {np.median([y[2] for y in ys]):.0f}")
        bb = collections.Counter(base_of_name(x[5]) for x in xs if x[1] >= 4)
        print("   典型から外れる RIS の多い基タスク:", [(k[:50], v) for k, v in bb.most_common(8)])
