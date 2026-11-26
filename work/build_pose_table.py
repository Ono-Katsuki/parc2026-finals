#!/usr/bin/env python3
"""採取した順方向デモの幾何を、逆転タスク用の把持姿勢表にまとめる。

## 鍵は「平均を取らないこと」
F33★② は運搬中の median(obj-ee) を使って全滅した。**θ は試行ごとに違うので
中央値を取ると打ち消し合い r≈0（中心掴み）になる**。ここでは平均も中央値も
取らず、**実在する1本（メドイド）を選ぶ**。近い順に最大 K 本まで残して
生成側の戦略群に渡す（どれも実際に成功した掴み方なので、外れが混じらない）。

型のキーは (物体, 置き場)。F33★⑬ で物体単位では足りないと判明済み。

    python work/build_pose_table.py --out work/grasp_poses_harvested.json
"""
from __future__ import annotations

import argparse, collections, glob, json, math
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent


def vec(p):
    """メドイド計算用。yaw はグリッパ対称なので π 周期に畳む。"""
    return np.array([p["r"] * math.cos(p["theta"]),
                     p["r"] * math.sin(p["theta"]),
                     p["dz"],
                     0.05 * math.cos(2 * p["yaw"]),
                     0.05 * math.sin(2 * p["yaw"])])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=str(R / "work/harvest_*.json"))
    ap.add_argument("--keep", type=int, default=5, help="型ごとに残す候補数")
    ap.add_argument("--min-n", type=int, default=8, help="型を採用する最小本数")
    ap.add_argument("--max-spread", type=float, default=0.05, help="採用する最大散らばり m")
    ap.add_argument("--out", default=str(R / "work/grasp_poses_harvested.json"))
    a = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(a.glob)):
        rows += json.load(open(f))
    ok = [r for r in rows if "deposit" in r]
    print(f"採取 {len(ok)} / 再生 {len(rows)}")

    by = collections.defaultdict(list)
    for r in ok:
        obj = r["object"]
        holders = [x for x in r["interest"] if x != obj]
        holder = holders[0] if len(holders) == 1 else (holders[0] if holders else "")
        by[f"{obj}__{holder}" if holder else obj].append(r)

    table, stats = {}, []
    for kind, rs in sorted(by.items()):
        V = np.stack([vec(r["deposit"]) for r in rs])
        D = np.linalg.norm(V[:, None] - V[None], axis=-1)
        order = np.argsort(D.sum(1))          # 他候補への総距離が小さい順
        picks = [rs[i]["deposit"] for i in order[:a.keep]]
        m = rs[order[0]]["deposit"]
        # 散らばり: 全部が同じ掴み方なら小さい。大きいなら型が混ざっている
        spread = float(np.median(D[order[0]]))
        # ★ 複数物体が動くタスク（マグ2個・戸棚の開閉付き）は「動いた物体」と
        #   「置き場」の同定を外す。本数が少なく散らばりが大きい型は捨てる。
        #   実例: porcelain_mug_1__plate_1 は n=4・散らばり0.092 で r=0.455＝別物。
        if len(rs) < a.min_n or spread > a.max_spread:
            stats.append((kind + "  ← 棄却", len(rs), m["r"], m["dz"], m["yaw"], spread))
            continue
        table[kind] = picks
        stats.append((kind, len(rs), m["r"], m["dz"], m["yaw"], spread))

    Path(a.out).write_text(json.dumps(table, ensure_ascii=False, indent=1))
    print(f"型 {len(table)} → {a.out}\n")
    print(f"{'型':52} {'本数':>4} {'r':>6} {'dz':>6} {'yaw':>7} {'散らばり':>7}")
    for k, n, r_, dz, yw, sp in sorted(stats, key=lambda x: -x[1]):
        print(f"{k[:52]:52} {n:4d} {r_:6.3f} {dz:6.3f} {yw:7.3f} {sp:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
