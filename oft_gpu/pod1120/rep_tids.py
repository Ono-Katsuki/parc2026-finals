#!/usr/bin/env python3
"""★ 11/21 作り直した手本のレグで「手本を差し替えた task_id」の一覧を作る(rt_split.py・rt_losers.py の第 4・第 3 引数)。
   束の orig.json(task_id → 元の手本の名前)と Pod の組み立て記録 rt_assemble_<組>.json(名前 → 採る / 元のまま)を突き合わせる。名前の接尾辞を削って数えない(11/21 T1 で 133/267 と数え違えた)。
   評価の課題(txt)のうち何本が差し替えか、同じ課題に差し替えと元のままの手本が混ざっていないかも出す。
   usage: rep_tids.py <orig.json> <rt_assemble.json> <評価の課題の txt> <出力 txt>   印 REP_TIDS_DONE"""
import json, re, sys
orig = json.load(open(sys.argv[1])); asm = json.load(open(sys.argv[2])); ev = [l.strip() for l in open(sys.argv[3]) if l.strip()]
tag = {r["name"]: r["tag"] for r in asm["rows"]}; print("組み立て記録", asm["n"], "本・採る", asm["replaced"], asm.get("why"))
rep = sorted(t for t, n in orig.items() if tag.get(n) == "採る"); miss = [t for t, n in orig.items() if n not in tag]
print(f"束 {len(orig)} 本 → 採る {len(rep)}・記録に無い名前 {len(miss)}")
open(sys.argv[4], "w").write("\n".join(rep) + "\n")
R = set(rep); inb = [t for t in ev if t in R]; print(f"評価 {len(ev)} 課題: 差し替え {len(inb)}・元のまま {len(ev) - len(inb)}")
# 同じ課題に、束に無い(元のままの)手本が別にあるか: 名前の中に task_id がそのまま入っている手本を数える
names = [r["name"] for r in asm["rows"]]; mix = 0
for t in inb[:400]:
    k = sum(1 for n in names if ("__" + t + "_") in n or n.startswith(t + "_")); mix += k > 1
print(f"差し替えた評価課題のうち、同じ task_id の手本が 2 本以上あるもの {mix}")
print("REP_TIDS_DONE", sys.argv[4])
