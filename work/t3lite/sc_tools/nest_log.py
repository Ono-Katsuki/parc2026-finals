#!/usr/bin/env python3
"""重ねた椀の回: 閉じ始めの手の位置(本当の上の椀の最初の位置から・cm)と、その回の結果を並べる(記録の読みだけ)。usage: nest_log.py <fxh/rq_<版>_<組>_<k>> <ep,ep,...>"""
import sys, json, numpy as np
b = sys.argv[1]; EP = [int(v) for v in sys.argv[2].split(",")]
R = json.load(open(b + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", [])); E = []; pt = 1e9
for l in open(b + ".dbg.jsonl"):
    if not l.startswith("{"): continue
    r = json.loads(l)
    if r["t"] < pt: E.append([])
    E[-1].append(r); pt = r["t"]
for k in EP:
    r = R[k]; L = E[k]; o0 = np.array(r["obj0"]); cl = [i for i in range(1, len(L)) if L[i]["g"] > 0 and L[i - 1]["g"] <= 0]
    print(f"ep {k} {r['task'][:52]} {'ok' if r['done'] and not r['collided'] else ('衝(done)' if r['done'] else ('衝' if r['collided'] else '--'))} s{r['steps']} 衝突物 { {a: round(v * 1000, 1) for a, v in (r.get('col_objs') or {}).items()} } 閉じ {len(cl)} 回")
    for i in cl[:3]:
        e = np.array(L[i]["e"]); j = min(i + 14, len(L) - 1); e2 = np.array(L[j]["e"]); pk = np.array(L[i]["prior"][:3])
        print(f"    t{L[i]['t']} 手 − 椀 {np.round((e - o0) * 100, 1)}cm・見当 − 椀 {np.round((pk - o0) * 100, 1)}cm・幅 {L[i]['w']:.4f} → 14 step 後 幅 {L[j]['w']:.4f} 手 z {100 * (e2[2] - o0[2]):+.1f} lf {L[i]['lf']:.2f} hf {L[i]['hf']} held {L[i]['held']}")
