#!/usr/bin/env python3
"""★ 11/08 先生の探索(ユーザーの指示)。本当の位置の先生が u40 で失敗した試行ごとに、
   掴む高さ(GRASP_DZ)・掴む点の水平のずらし・縁つまみの有無を振って、どのつまみがどの失敗を救うかを数える。手本作り専用。
   usage: teacher_search.py --fails work/t3lite/firstclose.log --out work/t3lite/tsearch.jsonl"""
import argparse, json, os, re, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--fails"); ap.add_argument("--out"); ap.add_argument("--all", type=int, default=0); ap.add_argument("--vars", default=""); a = ap.parse_args()
names = [l.strip() for l in open("work/evalcfg/t3_u40.txt") if l.strip() and not l.startswith("#")]
fails = set()
for l in open(a.fails):
    m = re.match(r"(.{58}) ep(\d) 成功 False", l)
    if m: fails.add((m.group(1).rstrip(), int(m.group(2))))
V = [dict(k="base"), dict(k="dz0", dz=0.0), dict(k="dz-1", dz=-0.01), dict(k="dz+4", dz=0.04), dict(k="x+2", off=(.02, 0)), dict(k="x-2", off=(-.02, 0)), dict(k="y+2", off=(0, .02)), dict(k="y-2", off=(0, -.02)), dict(k="norim", norim=1)]
V = [v for v in V if not a.vars or v["k"] in a.vars.split(",")]   # ★ --all 1 --vars base,dz-1: 成功していた試行も含めて全 80 で比べる(救う一方で壊していないか)
done = {(r["task"], r["ep"], r["v"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
out = open(a.out, "a"); DZ0 = M.GRASP_DZ
for n in names:
    eps = [0, 1] if a.all else [ep for ep in (0, 1) if (n[:58], ep) in fails]
    if not eps: continue
    bp = Path("work/t3_u55") / f"{n}.bddl"; ip = Path("work/t3_u55_init") / f"{n}.pruned_init"
    try: sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None)
    except BaseException: print("環境失敗", n[:60], flush=True); continue
    for ep in eps:
        for v in V:
            if (n, ep, v["k"]) in done: continue
            if v["k"] == "norim" and not any(k in sc.obj for k in ("bowl", "plate")): continue
            M.GRASP_DZ = v.get("dz", DZ0); sc.reset(ep); T = M.Teacher(); off = np.r_[v.get("off", (0, 0)), 0.0]
            if not v.get("norim") and any(k in sc.obj for k in os.environ.get("RIM_KEYS", "bowl,plate").split(",")): T.rim = M.rim_of(sc)   # ★ 11/10 RIM_KEYS: 縁つまみを椀・皿以外(マグ・フライパン)へ
            if os.environ.get("RIM_VIS") == "2": T.rim = None   # ★ 11/10 夜 RIM_VIS=2: 縁は名前の定数だけ(本当の形を使わない)・マグも。RIMV_AX=1 と組で指の向きの壁
            if os.environ.get("RIM_VIS") == "2" and M.rvis_of(sc.obj): T.rim = ((0.0, 0.0), 0.0); T.rimvis = M.rvis_of(sc.obj)
            elif os.environ.get("RIM_VIS") and T.rim is not None: T.rimvis = (0.040, 0.035) if "white_bowl" in sc.obj else (0.053, 0.052)
            D = dict(minxy=9.0, minz=9.0, maxup=-9.0, tclose=-1, wstall=-1.0, tcol=-1)   # ★ 11/10 失敗の型を数えるための記録
            while sc.t < M.MAXS and not sc.done:
                op = sc.op(); lifted = op[2] - sc.o0[2] > 0.02; e = sc.eef(); w = float(sc.o["robot0_gripper_qpos"][0])
                act = T.act(e, op if lifted else op + off, sc.tgt, w, sc.o0); xy = float(np.linalg.norm((e - op)[:2]))
                D["minxy"] = min(D["minxy"], xy); D["maxup"] = max(D["maxup"], float(e[2] - sc.o0[2]))
                if xy < 0.03: D["minz"] = min(D["minz"], float(e[2] - op[2]))
                if act[6] > 0 and D["tclose"] < 0: D["tclose"] = sc.t
                if act[6] > 0 and not lifted: D["wstall"] = w
                sc.step(act)
                if D["tcol"] < 0 and sc.collided(): D["tcol"] = sc.t
            r = dict(task=n, ep=ep, v=v["k"], ok=bool(sc.ok()), done=sc.done, col=sc.collided(), lift=round(sc.lift, 3), steps=sc.t, **{k: round(x, 4) if isinstance(x, float) else x for k, x in D.items()},
                     colobj=[k for k, x in sc.disp.items() if x > 0.001], tgtd=None if sc.tgt is None else round(float(np.linalg.norm((sc.op() - sc.tgt)[:2])), 3), upz=round(float(sc.op()[2] - sc.o0[2]), 3))
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush(); print(n[:55], ep, v["k"], "成功" if r["ok"] else "", r["lift"], "衝突" if r["col"] else "", flush=True)
    sc.env.close()
M.GRASP_DZ = DZ0; print("TSEARCH_DONE", flush=True)
