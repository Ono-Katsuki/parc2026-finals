#!/usr/bin/env python3
"""静止時は無害なのに衝突 100% のタスクで、何を動かしているかを特定する。

    venv/bin/python work/probe_reach.py

方策は使わない（重み 7.5GB と CPU 推論が要るため）。代わりに
**対象物へ真っ直ぐ手を伸ばす台本行動**で近似する。方策が取る経路とは違うが、
「対象物に近づくだけで監視対象が動くか」は判定できる。

判定側は pipeline/rollout.py:176-241 をそのまま写す（L1 1mm）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")
# wand(ImageMagick) は brew で入れても既定パスに無い。motion_blur に要る。
if "MAGICK_HOME" not in os.environ and os.path.isdir("/opt/homebrew/opt/imagemagick"):
    os.environ["MAGICK_HOME"] = "/opt/homebrew/opt/imagemagick"
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(Path.home() / "dev/LIBERO-plus"))

import numpy as np  # noqa: E402

THRESH = 0.001


def monitored(obs, interest):
    return {k[:-4]: np.asarray(obs[k]).copy()
            for k in obs
            if k.endswith("_pos") and not k.startswith("robot0")
            and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}


def reach(task_id: str, steps: int = 220) -> dict | None:
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest

    em = EnvironmentManager(EvalConfig())
    info = next((i for i in em.get_task_infos("libero_t1") if i.name == task_id), None)
    if info is None:
        print(f"  ★ タスクが見つからない"); return None

    interest = parse_obj_of_interest(info.bddl_file)
    env = em.create_env(info)
    try:
        init = em.get_perturbed_init_states(info, PerturbationConfig(), 1)
        env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))

        p0 = monitored(obs, interest)
        if not p0:
            print("  監視対象なし → 衝突しえない"); return None

        # 手を伸ばす先: obj_of_interest のうち、掴む対象らしいもの（最も近い）
        targets = {k[:-4]: np.asarray(obs[k]) for k in obs
                   if k.endswith("_pos") and k[:-4] in interest}
        if not targets:
            print("  対象物の位置が取れない"); return None
        eef = np.asarray(obs["robot0_eef_pos"])
        tname = min(targets, key=lambda k: np.linalg.norm(targets[k] - eef))
        goal = targets[tname]

        disp = {k: 0.0 for k in p0}
        first = {}
        for t in range(steps):
            cur = np.asarray(obs["robot0_eef_pos"])
            d = goal - cur
            a = np.zeros(dim)
            a[:3] = np.clip(d * 8.0, -1, 1)      # 位置制御で対象へ寄せる
            a[-1] = -1.0                          # グリッパは開いたまま
            obs, _, done, _ = env.step(a)
            for k, v0 in p0.items():
                c = obs.get(k + "_pos")
                if c is None:
                    continue
                dd = float(np.sum(np.abs(np.asarray(c) - v0)))
                if dd > disp[k]:
                    disp[k] = dd
                if dd > THRESH and k not in first:
                    first[k] = (t, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - goal)))
            if done:
                break

        print(f"  手を伸ばす対象: {tname}")
        bad = [(k, v) for k, v in sorted(disp.items(), key=lambda x: -x[1]) if v > THRESH]
        for k, v in sorted(disp.items(), key=lambda x: -x[1]):
            m = f"  ★ step {first[k][0]}、対象まで {first[k][1]*100:.1f}cm の時点で超過" if k in first else ""
            print(f"    {k:40s} {v:.6f}{m}")
        return {"task": task_id, "reach": tname, "n_monitored": len(p0),
                "n_bad": len(bad), "worst": max(disp.values()) if disp else 0.0}
    finally:
        try: env.close()
        except Exception: pass


if __name__ == "__main__":
    import json, re
    res = {t["task_name"]: t for t in json.load(
        open(R / "work/eval7/results/result_c500a05.json"))["tracks"][0]["tasks"]}
    rows = [(t["metrics"]["collision_rate"], t["success_rate"], n)
            for n, t in res.items() if not re.search(r"_(table|tb)_\d+", n)]
    rows.sort(reverse=True)
    # 静止時は無害だった 100% 衝突タスクと、0% の対照
    pick = [r for r in rows if r[0] >= 0.99][:4] + [r for r in rows if r[0] == 0.0][:3]
    for c, s, n in pick:
        print(f"\n########## 実測 衝突 {c*100:.0f}% / 成功 {s*100:.0f}% ##########")
        print(f"  {n[:76]}")
        try:
            reach(n)
        except Exception as e:
            print(f"  ★ 失敗: {type(e).__name__}: {str(e)[:100]}")
