#!/usr/bin/env python3
"""聞き直し(学習した「終わり」の出力が立った step)が、回のどの場面で起きたかを並べる。
   usage: rq_when.py <記録つきの名> <聞き直しなしの相手> <組_シャード…>
   出力: 1 行 = 聞き直しのあった回。聞き直しごとに [t・その直前の held・指幅 w・閉じる指令の累計 ncl・最後の閉じるからの step dsn・直前 5 step の終わりの出力 dl の最大]、聞き直しの前後で掴む見当(prior の先頭 3)がどれだけ動いたか、両方の版の結果"""
import json, sys, os, numpy as np
D = "work/t3lite/fxh/"; n, m = sys.argv[1], sys.argv[2]
ld = lambda nm, s: next((json.load(open(p)) for p in (f"{D}rq_{nm}_{s}.json", f"{D}{nm}_{s}.json") if os.path.exists(p)), None)
f = lambda e: ("ok" if e["done"] and not e["collided"] else "衝d" if e["done"] else "衝" if e["collided"] else "--") + str(e["steps"])
tot = dict(pre=0, post=0)
for s in sys.argv[3:]:
    j = ld(n, s); k = ld(m, s); E = []
    j = j if isinstance(j, list) else j.get("episodes") or j.get("results"); k = (k if isinstance(k, list) else k.get("episodes") or k.get("results")) if k else None
    for l in open(f"{D}rq_{n}_{s}.dbg.jsonl"):
        r = json.loads(l)
        if not E or r["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    assert len(E) == len(j), (s, len(E), len(j))
    for i, e in enumerate(E):
        if e[-1]["nrq"] == 0 and not any(r["dfire"] for r in e): continue
        out = []; rel = next((r["t"] for a, r in zip(e, e[1:]) if a["held"] and a["g"] > 0 and r["g"] <= 0), None)   # 最初の「持っていて開く」
        for a, b in zip(e, e[1:]):
            if b["nrq"] > a["nrq"]:
                ix = e.index(a); w5 = e[max(0, ix - 5):ix + 1]; dp = float(np.linalg.norm(np.array(b["prior"][:3]) - np.array(a["prior"][:3]))); dq = float(np.linalg.norm(np.array(b["prior"][3:6]) - np.array(a["prior"][3:6])))
                out.append(f"t{a['t']}(held{int(a['held'])} w{a['w']:.3f} ncl{a['ncl']} dsn{a['dsn']} dl{max(r['dl'] for r in w5 if r['dl'] is not None):+.1f} 掴む見当 {100 * dp:.0f}cm・置く見当 {100 * dq:.0f}cm 動く)")
        first = next((a["t"] for a, b in zip(e, e[1:]) if b["nrq"] > a["nrq"]), None); key = "pre" if (rel is None or (first is not None and first < rel)) else "post"; tot[key] += 1
        print(f"{s} ep{i:2d} {j[i]['task'][:46]:46s} {f(j[i]):6s} 相手 {f(k[i]) if k else '-':6s} 最初の開く t={rel} | " + " ".join(out)[:420])
print("聞き直しが最初の「持っていて開く」より前:", tot["pre"], "後:", tot["post"])
