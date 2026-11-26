#!/usr/bin/env python3
"""物差し(work/t3_bench 34 タスク)の対応比較(2026-09-09)。

基準線(すべて同じ 34 タスク・同じ条件 = 初期状態は bddl からサンプル):
  * t3oft 45k (T3 提出中)  … work/logs/chunks/bench_c*.json     2ep
  * f5rep     (T1/T2 提出) … work/logs/chunks_f5bench/f5_c*.json 1ep

★ 主要指標は**掴み率**。接近(EE)は必要条件にすぎない
  (f5rep は接近 23勝1敗なのに公式4本で 0/16。[[parc2026-approach-is-not-enough]])。

使い方: venv/bin/python work/compare_on_bench.py work/eval_t3broad_bench.json
"""
from __future__ import annotations
import collections, glob, json, statistics as st, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent


def per(rs):
    b = collections.defaultdict(list)
    for x in rs:
        b[x["task"]].append(x)
    return {t: {"ee": min(v["ee_to_obj_min"] for v in vs),
                "lift": max(v["obj_lift_max"] for v in vs),
                "mv": max(v["obj_moved"] for v in vs),
                "ok": sum(v["done"] and not v["collided"] for v in vs)} for t, vs in b.items()}


def load(*pats):
    rs = []
    for p in pats:
        for f in sorted(glob.glob(str(R / p))):
            rs += json.load(open(f))
    return per(rs)


def holder(t):
    s = t.lower()
    for k, n in (("on_top_of_the_cabinet", "戸棚・棚の天面"), ("cabinet_shelf", "戸棚・棚の天面"),
                 ("on_top_of_the_shelf", "戸棚・棚の天面"), ("drawer", "引き出しの中"),
                 ("microwave", "電子レンジ"), ("stove", "コンロ"), ("stack", "他の器の上"),
                 ("tray", "トレイ・籠"), ("basket", "トレイ・籠"), ("plate", "皿の上")):
        if k in s:
            return n
    return "その他"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__); return 1
    new = per([x for f in sys.argv[1:] for x in json.load(open(f))])
    base = {"t3oft 45k (T3提出)": load("work/logs/chunks/bench_c*.json"),
            "f5rep (T1/T2提出)": load("work/logs/chunks_f5bench/f5_c*.json")}
    meta = json.loads((R / "work/t3_bench/BENCH.json").read_text())
    com = sorted(set(new) & set.intersection(*[set(v) for v in base.values()]))
    print(f"物差し {len(new)} タスクを評価 / 3 者で共通 {len(com)} タスク\n")
    print(f"{'モデル':22} {'成功':>5} {'掴み>2cm':>9} {'物体が動いた':>12} {'10cm以内':>9} {'EE中央':>8}")
    for nm, d in [("★ 今回", new)] + list(base.items()):
        c = [d[t] for t in com]
        print(f"{nm:22} {sum(x['ok'] for x in c):5} {sum(1 for x in c if x['lift']>0.02):9} "
              f"{sum(1 for x in c if x['mv']>0.005):12} {sum(1 for x in c if x['ee']<0.10):9} "
              f"{st.median([x['ee'] for x in c]):8.3f}")
    for nm, d in base.items():
        wl = sum(1 for t in com if new[t]["lift"] > d[t]["lift"] + 0.005)
        ll = sum(1 for t in com if new[t]["lift"] < d[t]["lift"] - 0.005)
        we = sum(1 for t in com if new[t]["ee"] < d[t]["ee"] - 0.01)
        le = sum(1 for t in com if new[t]["ee"] > d[t]["ee"] + 0.01)
        print(f"\n  vs {nm}: 掴み {wl}勝{ll}敗 / 接近 {we}勝{le}敗")
    print("\n=== 機構別(今回の掴み率) ===")
    g = collections.defaultdict(list)
    for t in com:
        g[meta.get(t, {}).get("mechanism", "?")].append(new[t])
    for k, v in sorted(g.items()):
        print(f"  {k:18} n={len(v):3}  掴み {sum(1 for x in v if x['lift']>0.02):2}  成功 {sum(x['ok'] for x in v)}")
    print("\n=== 置き場の型別(今回 vs 45k の掴み) ===")
    g = collections.defaultdict(lambda: [0, 0, 0])
    for t in com:
        h = holder(t); g[h][0] += 1
        g[h][1] += new[t]["lift"] > 0.02
        g[h][2] += base["t3oft 45k (T3提出)"][t]["lift"] > 0.02
    for k, (n, a, b) in sorted(g.items(), key=lambda x: -x[1][0]):
        print(f"  {k:16} n={n:3}  今回 {a:2} / 45k {b:2}")
    print("\n★ 判定: 掴みが 45k と f5rep の**両方**を上回れば、スキルが未知タスクへ移った証拠。")
    print("  接近だけ上回っても不十分(f5rep は接近 23勝1敗で公式4本 0/16)。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
