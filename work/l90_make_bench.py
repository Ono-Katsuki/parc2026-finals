#!/usr/bin/env python3
"""LIBERO-90 のベンチ l90b を作る(2026-09-30、ユーザーの指示)。

物差し l90r(76 タスク: Light 15 / 背景 16 / カメラ 16 / RIS 15 / ノイズ 14)に足す:
  - 動きぶれのノイズ(noise 1〜10): l90r を作ったとき MAGICK_HOME が無く env 失敗で落ちた分を物差し候補(l90r_cand)から補う
  - Objects Layout 追加型: 取り置きの _add_4(l90r_ol_tasks)から基タスクを散らして
  - Objects Layout 移動型(新規): 人手デモの init で物体を LIBERO-plus の level と同じ大きさでずらし(shift_replay.make_shift)、
      採点と同じ静止の点検(10 step 後を基準に 60 step で 1mm)を通り、曲げたデモで実際に解ける配置だけを採る。
      bddl は基タスクの写し、init は libero_newobj/libero_90x/<id>.pruned_init(1 状態)、id は <基>_level{L}_sample{900+j}
      (学習用の shift_replay は sample 100+ なので重ならない)。tc_l90.json に登録。
出力: work/evalcfg/l90b_tasks.txt。学習側の物差し除外(make_mix / quarantine / audit)にも足す。

    ./venv/bin/python work/l90_make_bench.py --n-moved 16 --n-add 16 --n-blur 4
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from shift_replay import record_demo, find_roles, make_shift, warp_offsets, track  # noqa: E402
from replay_fast import bddl_language, base_of_name  # noqa: E402

EV = R / "work/evalcfg"
LPL = Path.home() / "dev/LIBERO-plus/libero/libero"


def idle_ok(env, state, settle=10, steps=60, thr=1e-3):
    """採点と同じ静止の点検: 10 step 後を基準に、さらに 60 step 零行動で非対象物の変位が 1mm 以下か。"""
    env.reset(); env.sim.set_state_from_flattened(state); env.sim.forward()
    dim = env.robots[0].action_dim
    for _ in range(settle):
        obs, _, _, _ = env.step(np.zeros(dim))
    p0 = {k: np.asarray(obs[k]).copy() for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos")}
    mx = 0.0
    for _ in range(steps):
        obs, _, _, _ = env.step(np.zeros(dim))
        for k, v in p0.items():
            mx = max(mx, float(np.sum(np.abs(np.asarray(obs[k]) - v))))
    return mx <= thr, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-moved", type=int, default=16)
    ap.add_argument("--n-add", type=int, default=16)
    ap.add_argument("--n-blur", type=int, default=4)
    ap.add_argument("--seed", type=int, default=90)
    ap.add_argument("--workdir", default="/tmp/l90b_wd")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tc = json.load(open(EV / "tc_l90.json"))
    names = {t["name"]: t["category"] for L in tc.values() for t in L}
    l90r = [l.strip() for l in open(EV / "l90r_tasks.txt") if l.strip()]
    cand = [l.strip() for l in open(EV / "l90r_cand.txt") if l.strip()]
    ol_add = [l.strip() for l in open(EV / "l90r_ol_tasks.txt") if l.strip()]
    unsolv = {l.strip() for l in open(EV / "l90_unsolvable_base.txt") if l.strip()}
    bases_r = sorted({base_of_name(t) for t in l90r})

    # 1) 動きぶれ(noise 1〜10)を候補から補う
    blur = [t for t in cand if t not in l90r and re.search(r"_noise_(\d+)$", t) and 1 <= int(re.search(r"_noise_(\d+)$", t).group(1)) <= 10]
    rng.shuffle(blur); blur = blur[: a.n_blur]
    # 2) 追加型: 場面が散るように基タスクを間引く
    rng.shuffle(ol_add); add = sorted(ol_add, key=lambda t: t.split("_")[0] + t.split("_")[1])[:: max(1, len(ol_add) // a.n_add)][: a.n_add]
    print(f"動きぶれ {len(blur)} / 追加型 {len(add)}", flush=True)

    # 3) 移動型を作る(pipeline の EnvironmentManager で評価と同じ env)
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    pool = sorted((R / "work/pool_human_l90").glob("*.npz"))
    metas = {f: json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in pool}
    by_base = {m["task_id"]: f for f, m in metas.items()}
    order = [b for b in bases_r if b in by_base and b not in unsolv]
    rng.shuffle(order)
    rows = [{"task_num": i, "task_id": b, "instruction": bddl_language(LPL / "bddl_files/libero_90x" / f"{b}.bddl"),
             "libero_plus_id": i, "suite": "libero_90x", "category": "Objects Layout", "difficulty_level": ""} for i, b in enumerate(order)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    import torch
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    moved, j = [], 0
    for b in order:
        if len(moved) >= a.n_moved:
            break
        info = infos.get(b); f = by_base[b]; d = np.load(f, allow_pickle=True); n = len(metas[f]["episodes"])
        env = em.create_env(info); interest = set(parse_obj_of_interest(info.bddl_file))
        level = [1, 2, 3, 4, 5][j % 5]; got = None
        for k in range(8):
            i = rng.randrange(n)
            acts = np.asarray(d[f"action_{i}"], np.float32); init = np.asarray(d[f"initstate_{i}"])
            rec = record_demo(env, init, acts, 10); roles = find_roles(rec) if rec else None
            if roles is None:
                break    # 掴まないタスク: この基タスクは飛ばす
            st, off = make_shift(env, init, level, rng, 10)
            if st is None:
                continue
            ok_idle, mx = idle_ok(env, st)
            if not ok_idle:
                continue
            # 解けるか: 曲げたデモで成功 ∧ 1mm
            env.reset(); env.sim.set_state_from_flattened(st); env.sim.forward()
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            o0 = {kk[:-4]: np.asarray(obs[kk]).copy() for kk in obs if kk.endswith("_pos") and not kk.startswith("robot0")
                  and not kk.endswith("_to_robot0_eef_pos") and kk[:-4] not in interest}
            dmax = {}
            def mon(o):
                for kk, v in o0.items():
                    c = o.get(kk + "_pos")
                    if c is not None:
                        dmax[kk] = max(dmax.get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
            _, done, _ = track(env, obs, rec, roles, warp_offsets(rec, roles, off), acts, lambda o, x: None, mon)
            if done and not any(v > 1e-3 for v in dmax.values()):
                got = (st, off, i, max(np.linalg.norm(v) for v in off.values()) * 100); break
        env.close()
        if got is None:
            print(f"  × {b[:60]}", flush=True); continue
        st, off, i, mx_cm = got
        tid = f"{b}_level{level}_sample{900 + j}"
        shutil.copy(LPL / "bddl_files/libero_90x" / f"{b}.bddl", LPL / "bddl_files/libero_90x" / f"{tid}.bddl")
        (LPL / "init_files/libero_newobj/libero_90x").mkdir(parents=True, exist_ok=True)
        torch.save(np.asarray(st, np.float64), LPL / "init_files/libero_newobj/libero_90x" / f"{tid}.pruned_init")
        moved.append(tid); j += 1
        print(f"  ○ {tid[-60:]}(level {level}、最大ずれ {mx_cm:.1f}cm、デモ {i})", flush=True)
    # 4) tc_l90.json に移動型を登録し、ベンチの一覧を書く
    L = tc["libero_90x"]
    have = {t["name"] for t in L}
    L += [{"name": t, "category": "Objects Layout"} for t in moved if t not in have]
    json.dump(tc, open(EV / "tc_l90.json", "w"), indent=0)
    bench = l90r + blur + add + moved
    (EV / "l90b_tasks.txt").write_text("\n".join(bench) + "\n")
    cats = {}
    for t in bench:
        c = names.get(t, "Objects Layout"); cats[c] = cats.get(c, 0) + 1
    print(f"l90b {len(bench)} タスク → {EV / 'l90b_tasks.txt'}  カテゴリ別 {cats}", flush=True)


if __name__ == "__main__":
    main()
