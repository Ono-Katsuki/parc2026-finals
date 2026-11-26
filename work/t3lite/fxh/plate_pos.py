#!/usr/bin/env python3
"""E 型(皿へ置く)の物差しの状態ごとに、皿の本当の位置と、通しのログの置き場の見当(最初・補正後)を並べる(見るだけ)。usage: plate_pos.py <課題名> <fxh/rq_…(拡張子なし)>"""
import sys, json, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(f"work/t3_drw_init_h/{st}.pruned_init", weights_only=False)
R = json.load(open(_av[2] + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", R)); D = [json.loads(l) for l in open(_av[2] + ".dbg.jsonl")]
eps = []; cur = None; pt = 10 ** 9
for r in D:
    if cur is None or r["t"] <= pt: cur = []; eps.append(cur)
    cur.append(r); pt = r["t"]
idx = [i for i, r in enumerate(R) if r["task"] == st]
for k, i in enumerate(idx):
    env.reset(); env.sim.set_state_from_flattened(np.asarray(S[R[i]["ep"]])); env.sim.forward(); m = env.sim.model; d = env.sim.data
    pl = d.body_xpos[m.body_name2id("plate_1_main")].copy(); bw = d.body_xpos[m.body_name2id("akita_black_bowl_1_main")].copy(); E = eps[i]
    p0 = np.array(E[0]["prior"][3:6]); rf = [np.array(r["r1"]) + np.array(r["e"]) for r in E if r["held"]]; rel = [r for r in E if r["t"] > 60 and r["g"] < 0 and E[E.index(r) - 1]["g"] > 0]
    hr = np.array(rel[0]["e"]) if rel else None
    print(f"#{R[i]['ep']} done {R[i]['done']} 皿 {pl} 椀 {bw} | 置き場の見当 最初 − 皿 cm {np.round((p0 - pl) * 100, 1)} | 持っている間の補正後 − 皿 cm 中央 {np.round((np.median(rf, 0) - pl) * 100, 1) if rf else None} | 最初に開いた t {rel[0]['t'] if rel else None} 手 − 皿 cm {np.round((hr - pl) * 100, 1) if hr is not None else None} ry {E[0]['ry'][:5] if 'ry' in E[0] else None}")
