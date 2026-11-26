#!/usr/bin/env python3
"""★ 10/31 深夜 見た目の変種の「はぐれ手本」を典型の軌道に揃える(移植の一覧を作る)。記録 records/2026-10-30/r3x.md。
r3t1m 24k(memE 377 課題)で、同じ基タスクの見た目の兄弟の典型(medoid)から 4cm 以上ずれた手本の課題は成功 28/45(62%)、ほかは 303/332(91%)。
見た目の変種(照明・背景・ノイズ・カメラ)は物理が同じ → 典型の手本の行動列を再生すれば同じく成功する(移植 452/452)。
ここでは一覧だけ: 対象カテゴリ(既定 ノイズ・カメラ)の課題のうち、選ばれる手本(r3_select_demos と同じ鍵)が典型から --min-dev cm 以上ずれる課題 → {課題: [典型の npz, 0]}。
典型 = 基タスクごとに、見た目の 4 カテゴリの全成功手本(init 0・300 step 未満)の手先の経路(時間で 40 点に揃える)で、塊の中にあり短く滑らかなもの(下の med)。
回すのは r3_transplant.sh <名前>(出力 r3gen/<名前>_i0)。選ぶ側は r3_select_demos.py --prefer <名前>_i0。
  usage: r3_canon_plan.py $P <tc.json> --out tplcan [--cats "Sensor Noise,Camera Viewpoints"] [--min-dev 4]
"""
import argparse, collections, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--out", required=True)
ap.add_argument("--cats", default="Sensor Noise,Camera Viewpoints")
ap.add_argument("--min-dev", type=float, default=4.0)
a = ap.parse_args()
KIT = "/work/kit" if os.path.exists("/work/kit") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f"{KIT}/work/teacher", KIT, f"{KIT}/work"]
from tv1_common import base_of_name  # noqa: E402

P = a.P.rstrip("/") + "/"
cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
VIS = ("Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints")
DST = tuple(c.strip() for c in a.cats.split(","))


def rs(p, n=40):
    t = np.linspace(0, len(p) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(p) - 1); w = (t - i)[:, None]
    return p[i] * (1 - w) + p[j] * w


best = {}; vis = collections.defaultdict(list)
for d in sorted(glob.glob(P + "r3gen/*")):
    dn = os.path.basename(d)
    if dn in ("_smooth_src", "evr1gv_i0", a.out + "_i0") or "90" in dn or dn.endswith("sel") or dn.startswith("tchr") or dn == "dgte_t1m200":
        continue
    for f in glob.glob(d + "/*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        t = m["task_id"]; c = cat.get(t)
        if c is None or int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42 or not e.get("success") or e.get("collided"):
            continue
        s = np.asarray(z["state_0"], np.float64)
        if len(s) >= 300 or len(s) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(s[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        rec = (rs(s[:, :3]), len(s), ej, dn, f)
        if c in VIS:
            vis[base_of_name(t)].append(rec)
        if c in DST:
            k = (0 if dn.startswith("ppds") else 1, ej)
            if t not in best or k < best[t][0]:
                best[t] = (k, rec)
# ★ 典型の選び方: medoid だと 2 つの山が同じ大きさの基タスク(LIVING_ROOM_SCENE6: 285 step の山 92 本 / 246 step の山 90 本)で長い方を取る。
#   → 1.5cm 以内に兄弟が max(5, 15%) 本以上いる「塊の中の」手本のうち、step + 10×(兄弟との平均距離 cm) + 5×手先 jerk が最小のもの。
med = {}
for b, xs in vis.items():
    A = np.stack([r[0] for r in xs]); D = np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1)
    dense = (D < 0.015).sum(1) >= max(5, 0.15 * len(xs))
    sc = np.array([r[1] for r in xs]) + 10 * D.mean(1) * 100 + 5 * np.array([r[2] for r in xs])
    sc[~dense] = np.inf
    med[b] = xs[int(sc.argmin())] if np.isfinite(sc).any() else xs[int(D.sum(1).argmin())]
plan = {}; dev_all = []; per = collections.Counter()
for t, (_, r) in best.items():
    b = base_of_name(t)
    if b not in med:
        continue
    dv = float(np.linalg.norm(r[0] - med[b][0], axis=-1).mean()) * 100; dev_all.append(dv)
    if dv >= a.min_dev and med[b][4] != r[4]:
        plan[t] = [med[b][4], 0]; per[b] += 1
(json.dump(plan, open(P + a.out + ".json", "w")))
open(P + a.out + ".txt", "w").write("\n".join(sorted(plan)) + "\n")
print(f"{a.cats}: 手本のある課題 {len(best)}・典型からのずれ 中央 {np.median(dev_all):.1f}cm → {a.min_dev}cm 以上 {len(plan)} 課題 → {P}{a.out}.json")
for b, n in per.most_common(40):
    m = med[b]
    print(f"  {n:3d}  典型 {m[1]} step・jerk {m[2]:.2f}({m[3]})  {b[:80]}")
