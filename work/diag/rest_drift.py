#!/usr/bin/env python3
"""10/31 深夜 穴の課題が静止だけで衝突になるか(= 誰にも解けない)を確かめる。records/2026-10-30/r3x.md。
pp_direct の失敗で、掴み方を変えても非対象物の変位が毎回同じ(black bowl from table center の _add_5 で 1.9mm、_add_29 で 641mm)
→ ロボットが触らなくても物が動いている疑い(LIVING_ROOM_SCENE1 の ketchup 544mm と同じ型)。
採点と同じ手順(seed 42・init 0・10 step 静止の後の位置が基準)で、行動 0(グリッパ開)のまま --steps step 待ち、非対象物の最大変位(L1、採点と同じ 1mm)を出す。
  usage: rest_drift.py --tasks-file <穴の一覧> --out <jsonl> [--steps 300] [--shard i/n]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import Envs, nonint_p0  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks-file", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--shard", default="0/1")
ap.add_argument("--workdir", default="/work/tv1_wd_rest")
a = ap.parse_args()
si, sn = (int(x) for x in a.shard.split("/"))
tids = [l.strip() for l in open(a.tasks_file) if l.strip()]
tids = [t for i, t in enumerate(tids) if i % sn == si]
E = Envs(tids, f"{a.workdir}_{si}")
with open(a.out, "a") as fo:
    for tid in tids:
        try:
            info, env, interest = E.make(tid)
            init = E.em.get_perturbed_init_states(info, E.PC(), 1)
            dim = env.robots[0].action_dim
            random.seed(42); np.random.seed(42)
            env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
            o = None
            for _ in range(10):
                o, _, _, _ = env.step(np.zeros(dim))
            p0 = nonint_p0(o, interest); mx = {k: 0.0 for k in p0}; t1 = {}
            act = np.zeros(dim); act[6] = -1.0
            for t in range(a.steps):
                o, _, _, _ = env.step(act)
                for k, v in p0.items():
                    d = float(np.sum(np.abs(np.asarray(o[k + "_pos"]) - v)))
                    if d > mx[k]:
                        mx[k] = d
                    if d > 0.001 and k not in t1:
                        t1[k] = t
            k = max(mx, key=mx.get) if mx else ""
            r = {"task_id": tid, "max_mm": round(mx.get(k, 0.0) * 1000, 2), "obj": k, "first_1mm_step": t1.get(k),
                 "n_over_1mm": sum(v > 0.001 for v in mx.values())}
            env.close()
        except Exception as ex:
            r = {"task_id": tid, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
        fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
        print(json.dumps(r, ensure_ascii=False)[:200], flush=True)
print("REST_DONE", flush=True)
