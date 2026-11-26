#!/usr/bin/env python3
"""11/01 不可能族の確かめ直し(records/2026-10-30/r3x.md「T2 の上限の見積もり」の (1))。

公式の採点コード(本選リポ pipeline/rollout.py)と同じ手順: init 0 を入れて 0 の行動で 10 step → その時点の位置を基準に、
obj_of_interest 以外の物(*_pos、robot0・*_to_robot0_eef_pos を除く)の L1 変位の最大を、続く 300 step の静止で測る。
1mm を超えたら、方策が何もしなくても衝突 = その課題は解けない。超えなければ「静止で物が動く」は不可能の理由にならない。
比べ: 自前の判定(rest_drift)と同じ「step 1 の位置を基準」の値も出す。
usage: python rest_official.py <本選リポ> <出力 json> [基タスクの接頭辞 ...]   (既定は work/evalcfg/unsolvable_base.txt)
       TASKS_FILE=<一覧> なら接頭辞の代わりに一覧の課題を全部。PER_CAT(既定 2)= 接頭辞ごと・カテゴリごとに測る変種の数。課題と LIBERO-plus のスイートは work/evalcfg/tc.json から
       (公式の libero_t1/t2 スイートは例題だけで、籠の課題が入っていない)。env・init・obj_of_interest は公式の EnvironmentManager のまま。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # LIBERO の init は numpy の pickle(採点環境の torch は既定が False)

FIN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(FIN))
from pipeline.config import EvalConfig  # noqa: E402
from pipeline.environment import EnvironmentManager, TaskInfo  # noqa: E402

W = Path(__file__).resolve().parent
prefixes = sys.argv[3:] or [l.strip() for l in open(W / "evalcfg/unsolvable_base.txt") if l.strip()]
per = int(os.environ.get("PER_CAT", "2"))
tc = json.load(open(W / "evalcfg/tc.json"))
em = EnvironmentManager(EvalConfig())
rows = []
exact = [l.strip() for l in open(os.environ["TASKS_FILE"]) if l.strip()] if os.environ.get("TASKS_FILE") else None
for suite_name, L in tc.items():
    want = {}
    if exact:   # ★ 11/02 TASKS_FILE: 課題名の一覧をそのまま全部測る(T2 の解ける見込みの穴 172)
        cat_of = {t["name"]: t["category"] for t in L}
        want = {n: ("一覧", cat_of[n]) for n in exact if n in cat_of}
    for p in ([] if exact else prefixes):
        byc = {}
        for t in sorted(L, key=lambda t: t["name"]):
            if t["name"].startswith(p):
                byc.setdefault(t["category"], []).append(t["name"])
        for c, names in byc.items():
            for nm in names[:: max(1, len(names) // per)][:per]:
                want[nm] = (p, c)
    if not want:
        continue
    suite = em.get_task_suite(suite_name)
    idx = {suite.get_task(i).name: i for i in range(suite.get_num_tasks())}
    print(f"{suite_name}: {len(want)} 課題を測る(スイートに無い {sum(n not in idx for n in want)})", flush=True)
    for nm, (p, c) in sorted(want.items(), key=lambda x: (x[1], x[0])):
        if nm not in idx:
            continue
        i = idx[nm]; task = suite.get_task(i)
        pick = [TaskInfo(task_id=i, name=task.name, language=task.language, bddl_file=suite.get_task_bddl_file_path(i),
                         init_states=suite.get_task_init_states(i), benchmark_name=suite_name)]
        suite_label = f"{suite_name}/{c}"
        for ti in pick:
            t0 = time.time()
            env = em.create_env(ti)
            ooi = em.get_obj_of_interest(ti)
            init = ti.init_states[0]
            init = init.numpy() if hasattr(init, "numpy") else np.asarray(init)
            env.reset()
            env.sim.set_state_from_flattened(init)
            env.sim.forward()
            z = np.zeros(env.robots[0].action_dim)
            d10, d1, first = {}, {}, {}
            p1 = p10 = None
            for s in range(310):
                obs, _, done, _ = env.step(z)
                pos = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                       if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
                if s == 0:
                    p1 = pos
                if s == 9:
                    p10 = pos   # 公式の基準(10 回目の dummy step の後の観測)
                for n, v in pos.items():
                    d1[n] = max(d1.get(n, 0.0), float(np.abs(v - p1[n]).sum()))
                    if p10 is not None and s > 9:
                        d = float(np.abs(v - p10[n]).sum())
                        if d > d10.get(n, 0.0):
                            d10[n] = d
                        if d > 0.001 and n not in first:
                            first[n] = s - 9   # 方策の何 step 目で 1mm を超えたか
            env.close()
            w10 = max(d10.items(), key=lambda x: x[1]) if d10 else ("", 0.0)
            w1 = max(d1.items(), key=lambda x: x[1]) if d1 else ("", 0.0)
            r = dict(suite=suite_label, prefix=p, task=ti.name, ooi=sorted(ooi), worst_official=[w10[0], round(w10[1] * 1000, 2)],
                     worst_from_step1=[w1[0], round(w1[1] * 1000, 2)], collided_official=w10[1] > 0.001,
                     first_over_1mm={k: v for k, v in sorted(first.items(), key=lambda x: x[1])[:3]}, sec=round(time.time() - t0, 1))
            rows.append(r)
            print(f"  {ti.name[:90]}: 公式の基準 {r['worst_official']}mm {'★衝突' if r['collided_official'] else 'OK'}"
                  f" / step1 基準 {r['worst_from_step1']}mm / 1mm 超え {r['first_over_1mm']}", flush=True)
            OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
n = len(rows); c = sum(r["collided_official"] for r in rows)
print(f"REST_OFFICIAL_DONE: {n} 本中 公式の基準で静止のまま衝突 {c}")
