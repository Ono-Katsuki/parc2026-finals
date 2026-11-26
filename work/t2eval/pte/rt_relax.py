#!/usr/bin/env python3
"""★ 11/22 T2 の作り直しで「均しで採れず」だった本を、落ちた理由で分け、滑らかさの線(行動の 3 階差分 ≤ 元)だけを緩めたら家族ごとの差し替え率がどうなるかを数える(sim なし・読むだけ)。
   再生の成否(成功・衝突なし)と step ≤ 元 の線は動かさない。回転などの検査(rt_zfilter)はここでは当てていない = 緩めて増える本数は上限(この後 zfilter で一部が抜ける。採れた本では 3822 → 3132 = 82% が残った)。
   usage: rt_relax.py <段の名前...>   (rt/t2L.final の「段:」の並び)   出力: 理由の内訳・緩め方ごとの家族の表   印 RT_RELAX_DONE"""
import collections, glob, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); import rt_smooth as S

SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$")   # rt_famsplit.py と同じ


def fam(t): return SUF.sub("", t)


back = {Path(v).name: (k, v) for k, v in S.pairs()}; best = {}; O = {}   # 元の名前 → (成功した段の中で最小の a3 の比, その step の比) / None
for n in sys.argv[1:]:
    for f in sorted(glob.glob(str(S.R / n / "out" / "*.npz"))):
        if Path(f).name not in back: continue
        k = back[Path(f).name][0]; s = S.M(f)
        if k not in O: O[k] = S.M(S.ORIG / k)
        o = O[k]; best.setdefault(k, None)
        if s["ok"] and o["ok"] and s["steps"] <= o["steps"]:
            r = s["a3"] / max(o["a3"], 1e-12)
            if best[k] is None or r < best[k]: best[k] = r
U = json.load(open(S.R / "t2L_takeU.json")); Z = json.load(open(S.R / "t2L_takeUz.json"))
print(f"均しを試した本 {len(best)}・採った(検査の前){len(U)}・検査の後 {len(Z)}")
miss = {k: v for k, v in best.items() if k not in U}
nok = [k for k, v in miss.items() if v is None]
print(f"均しで採れず {len(miss)}: どの段でも再生が通らない(失敗・衝突・step が元より長い){len(nok)}・再生は通るが 3 階差分 > 元 {len(miss) - len(nok)}")
rs = sorted(v for v in miss.values() if v is not None)
for c in (1.05, 1.1, 1.2, 1.5, 2.0, 1e9): print(f"   3 階差分の比 ≤ {c if c < 1e8 else '無制限'}: {sum(r <= c for r in rs)} 本")
tot = collections.Counter(); rep = collections.Counter()
import importlib.util
dm = None
for p in ("records/2026-11-21/t2rt_split/demo_meta_t2.json", "work/t2eval/pte/pod1121b/demo_meta_t2.json"):
    if Path(p).exists(): dm = json.load(open(p)); break
if dm is None:   # 手本の表が無ければ、均しを試した本だけで家族を数える(元のままの手本は表から)
    print("手本の表(demo_meta)が Mac に無い → 家族の手本の総数は famsplit_t2.txt の表から読む")
    for l in open("records/2026-11-21/t2rt_split/famsplit_t2.txt"):
        m = re.match(r"  (\S+)\s+(\d+)\s+(\d+)\s+(\d+)\(", l)
        if m: tot[m.group(1)[:60]] = int(m.group(2))
for k in Z: rep[fam(O[k]["tid"])[:60]] += 1
add = {c: collections.Counter() for c in (1.1, 1.2, 1e9)}
for k, v in miss.items():
    if v is None: continue
    for c in add:
        if v <= c: add[c][fam(O[k]["tid"])[:60]] += 1
print("家族(頭 60 字)                                                 手本 今の差替  +1.1 倍  +1.2 倍  +無制限  (率 %: 今 → 1.2 倍 → 無制限)")
for f in sorted(tot, key=lambda f: -rep[f] / max(tot[f], 1)):
    n = tot[f]; print(f"  {f:60s} {n:4d} {rep[f]:5d} {add[1.1][f]:7d} {add[1.2][f]:7d} {add[1e9][f]:7d}   {100 * rep[f] / n:3.0f} → {100 * (rep[f] + add[1.2][f]) / n:3.0f} → {100 * (rep[f] + add[1e9][f]) / n:3.0f}")
for lab, c in (("今", None), ("1.1 倍", 1.1), ("1.2 倍", 1.2), ("無制限", 1e9)):
    g = lambda f: (rep[f] + (add[c][f] if c else 0)) / max(tot[f], 1)
    for th in (.9, .8, .5):
        F = [f for f in tot if g(f) >= th]; print(f"  {lab:6s} 差し替え率 ≥ {int(th * 100)}% の家族 {len(F):2d}・手本 {sum(tot[f] for f in F):4d}・差し替え {sum(rep[f] + (add[c][f] if c else 0) for f in F):4d}")
print("RT_RELAX_DONE")
