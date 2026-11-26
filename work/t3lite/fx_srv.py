#!/usr/bin/env python3
"""★ 11/14 提出サーバの方策(MyPolicy)を fx4 と同じ場面・同じ種で直接回す(測定専用)。什器の経路の「Qwen の点の誤差」と結果を 1 行ずつ。
   usage: fx_srv.py [stem …]   env: SUB(work/t3sub_g) EPS(4) LO(0) TR(0) SHARD   終わりの印 FXSRV_DONE"""
import os, re, sys, json
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import fx4 as F; sys.argv = _av
import numpy as np
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
M = F.M; R = Path(__file__).resolve().parents[2]; SUB = R / os.environ.get("SUB", "work/t3sub_g"); sys.path.insert(0, str(SUB)); os.chdir(SUB); import policy_server as PS; P = PS.MyPolicy(); os.chdir(R)
EPS = int(os.environ.get("EPS", 4)); LO = int(os.environ.get("LO", 0)); TR = int(os.environ.get("TR", 0)); stems = _av[1:] or sorted(F.BENCH); n = ok = 0
if os.environ.get("SHARD"): k_, n_ = map(int, os.environ["SHARD"].split("/")); stems = stems[k_::n_]
for stem in stems:
    sc = M.Scene(F.BD / (stem + ".bddl")); lang = re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).strip()
    for ep in range(LO, LO + EPS):
        sc.ends = M.TX().end_states(F.BENCH[stem]["source"]); sc.reset(ep); mode, A, B, yt = F.points(sc); P.reset(instruction=lang); jn = F.joint(F.goal(sc)[1]); first = True
        while sc.t < 300 and not sc.done:
            a = np.asarray(P.get_action(dict(sc.o)), float)
            if P.prior is not None and first:
                first = False; fa = None if P.fA is None else np.asarray(P.fA)
                print(f"  {stem[2:44]} ep{ep} 型 {P.fx}(先生 {mode}) A の誤差 {'-' if fa is None or A is None else np.round((fa - A) * 1000, 1)}mm 向き {P.yth:+.0f}(先生 {'-' if yt is None else round(float(yt))})", flush=True)
            if TR and sc.t % TR == 0: print(f"    t{sc.t:3d} w {float(sc.o['robot0_gripper_qpos'][0]):.4f} q {F.jq(sc.env.sim, jn):+.3f} e {np.round(sc.eef(), 3)} a {np.round(a[:3], 2)} y {a[5]:+.2f} g {a[6]:+.0f}", flush=True)
            sc.step(a)
        n += 1; ok += sc.ok(); print(json.dumps(dict(task=stem[:58], ep=ep, done=bool(sc.done), collided=bool(sc.collided()), success=bool(sc.ok()), steps=sc.t)), flush=True)
    sc.env.close()
print("FXSRV_DONE 成功", ok, "/", n, flush=True)
