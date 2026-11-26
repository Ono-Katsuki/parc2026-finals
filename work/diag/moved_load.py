#!/usr/bin/env python3
"""10/31 T2 の物体配置 *_moved(185 課題)が採点と同じ経路で起動できるかを 1 課題ずつ確かめる。records/2026-10-30/r3x.md。
r3 の網羅率では「init の次元が合わず起動できない = 採点のコードも同じ所で落ちる」として不可能に数えていた(collect_dpo の除外)。
ここでは LIBERO-plus の get_task_init_states(採点の pipeline/environment.py と同じ)→ env.reset → set_state_from_flattened を
1 課題ずつ行い、起動できるか・init と sim の状態の次元・bddl を出す。起動できる課題があれば網羅の対象に戻す。
  usage: moved_load.py --out <jsonl> [--tasks-file F] [--shard i/n]
"""
import argparse
import json
import re
import sys

sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import Envs, base_of_name  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--tasks-file", default="")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--workdir", default="/work/tv1_wd_moved")
a = ap.parse_args()
si, sn = (int(x) for x in a.shard.split("/"))
if a.tasks_file:
    tids = [l.strip() for l in open(a.tasks_file) if l.strip()]
else:
    cat = {r["name"]: r["category"] for rows in json.load(open("/work/kit/work/evalcfg/tc.json")).values() for r in rows}
    tids = sorted(t for t, c in cat.items() if c == "Objects Layout" and base_of_name(t).endswith("_moved"))
tids = [t for i, t in enumerate(tids) if i % sn == si]
E = Envs(tids, f"{a.workdir}_{si}")
with open(a.out, "a") as fo:
    for tid in tids:
        try:
            info, env, interest = E.make(tid)
            init = E.em.get_perturbed_init_states(info, E.PC(), 1)
            env.reset()
            sim_dim = int(env.sim.get_state().flatten().shape[0])
            try:
                env.sim.set_state_from_flattened(init[0]); ok, err = True, ""
            except ValueError as ex:
                ok, err = False, str(ex)[:120]
            r = {"task_id": tid, "loads": ok, "init_dim": int(init.shape[1]), "sim_dim": sim_dim, "n_init": int(init.shape[0]),
                 "bddl": re.sub(r".*/", "", info.bddl_file), "err": err}
            env.close()
        except Exception as ex:
            r = {"task_id": tid, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
        fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
        print(json.dumps(r, ensure_ascii=False)[:220], flush=True)
print("MOVED_DONE", flush=True)
