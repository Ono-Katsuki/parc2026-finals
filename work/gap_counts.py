#!/usr/bin/env python
"""R2 自己収集プールの (カテゴリ × 基タスク) 採用本数を数えて JSON に書く(2026-09-25、ユーザーの指示)。
rp_pick_tasks.py --gap-json がこれを読み、薄いセルから先に引く。使い方: ./venv/bin/python work/gap_counts.py --out work/evalcfg/gap_counts.json"""
import argparse, json, re, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
fold = lambda b: re.sub(r"_moved$", "", b)
ap = argparse.ArgumentParser()
ap.add_argument("--pools", default="work/pool_mac_t12,work/pool_mac_t12_pi,work/pool_mac_t12_rb,work/pool_mac_t12_pi_rb")
ap.add_argument("--out", required=True)
a = ap.parse_args()
cnt = defaultdict(Counter); att = defaultdict(Counter); offs = defaultdict(lambda: defaultdict(set))   # 採用本数 / 試行本数(失敗込み) / 使った init ブロック
# ★ 09/28: 成功本数は行動列の sha1 で一意化して数える(Objects Layout は init が 1 つで、決定的な OFT 教師の 4 ep は
#   ビット一致の複製。make_mix も同じ鍵で落とすので、被覆はここで数えた本数が実体)。ファイルは不変なのでパスで cache
import hashlib
cache_p = Path(a.out).with_name("gap_cache.json")
cache = json.loads(cache_p.read_text()) if cache_p.is_file() else {}
seen_h = set(); n_new = 0
for p in a.pools.split(","):
    for f in sorted((R / p).glob("*.npz")):
        k = f"{p}/{f.name}"
        if k not in cache:
            try:
                d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
                hs = [hashlib.sha1(np.ascontiguousarray(d[f"action_{i}"]).tobytes()).hexdigest()
                      for i, e in enumerate(m["episodes"]) if e.get("success") and not e.get("collided")]
            except Exception:
                continue
            cache[k] = {"c": m["category"], "b": fold(base_of(m["task_id"])), "att": len(m["episodes"]), "h": hs,
                        "o": int(m.get("init_off", 0))}; n_new += 1
        r = cache[k]; b = r["b"]; c = r["c"]
        att[c][b] += r["att"]
        for h in r["h"]:
            if h in seen_h: continue
            seen_h.add(h); cnt[c][b] += 1; offs[c][b].add(r.get("o", 0))
if n_new:
    tmp = cache_p.with_suffix(".tmp"); tmp.write_text(json.dumps(cache)); tmp.replace(cache_p)
out = {c: {b: {"succ": cnt[c][b], "att": att[c][b], "offs": sorted(offs[c][b])} for b in att[c]} for c in att}
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=0))
for c in sorted(cnt):
    v = np.array(sorted(cnt[c].values()))
    hopeless = [b for b in att[c] if att[c][b] >= 40 and cnt[c][b] == 0]
    print(f"{c:24s} 基タスク {len(v):2d} 合計 {v.sum():5d} 最小 {v.min():3d} 中央 {int(np.median(v)):3d} | 試行40+で成功0: {len(hopeless)}", flush=True)
