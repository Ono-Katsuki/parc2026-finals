#!/usr/bin/env python3
"""`put both A and B` で何に衝突しているかを、ローカル CPU だけで特定する。

    venv/bin/python work/probe_collision.py

GPU も方策も要らない。知りたいのは
  1. 実行時に **衝突判定される物体の集合**（bddl の :objects からは読めない。
     観測キー `*_pos` で robot0 以外、かつ obj_of_interest を除いたもの）
  2. その物体が **何もしなくても動くか**（初期状態の落ち着きで 1mm 動くなら、
     方策の巧拙以前に判定を通過できない）

判定側の実装は pipeline/rollout.py:176-241 をそのまま写す:
    d = np.sum(np.abs(cur - p0))         # L1、3軸の和
    collided = any(d > 0.001)            # 1mm
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")
# wand(ImageMagick) は brew で入れても既定パスに無い。motion_blur に要る。
if "MAGICK_HOME" not in os.environ and os.path.isdir("/opt/homebrew/opt/imagemagick"):
    os.environ["MAGICK_HOME"] = "/opt/homebrew/opt/imagemagick"   # macOS。Linux は osmesa/egl
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(Path.home() / "dev/LIBERO-plus"))

import numpy as np  # noqa: E402

THRESH = 0.001


def monitored(obs: dict, interest: set[str]) -> dict[str, np.ndarray]:
    """rollout.py:178-185 と同じ規則で監視対象を作る。"""
    return {k[:-4]: np.asarray(obs[k]).copy()
            for k in obs
            if k.endswith("_pos")
            and not k.startswith("robot0")
            and not k.endswith("_to_robot0_eef_pos")
            and k[:-4] not in interest}


def probe(task_id: str, steps: int = 120) -> None:
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest

    em = EnvironmentManager(EvalConfig())
    infos = em.get_task_infos("libero_t1")
    info = next((i for i in infos if i.name == task_id), None)
    if info is None:
        print(f"★ タスクが見つからない: {task_id}")
        return

    interest = parse_obj_of_interest(info.bddl_file)
    env = em.create_env(info)
    try:
        init = em.get_perturbed_init_states(info, PerturbationConfig(), 1)
        env.reset()
        env.sim.set_state_from_flattened(init[0])
        env.sim.forward()
        dummy = np.zeros(env.robots[0].action_dim)
        for _ in range(10):                      # rollout.py と同じ落ち着かせ
            obs, _, _, _ = env.step(dummy)

        p0 = monitored(obs, interest)
        print(f"\n=== {task_id[:70]} ===")
        print(f"  指示: {info.language}")
        print(f"  obj_of_interest ({len(interest)}): {sorted(interest)}")
        print(f"  監視対象 ({len(p0)}): {sorted(p0)}")
        if not p0:
            print("  → 監視対象なし。この構成では衝突判定が発生しえない")
            return

        # 何もしない（ゼロ行動）で steps 進め、監視対象がどれだけ動くか
        disp = {k: 0.0 for k in p0}
        for _ in range(steps):
            obs, _, done, _ = env.step(dummy)
            for k, v0 in p0.items():
                cur = obs.get(k + "_pos")
                if cur is not None:
                    d = float(np.sum(np.abs(np.asarray(cur) - v0)))
                    disp[k] = max(disp[k], d)
            if done:
                break

        print(f"\n  ゼロ行動で {steps} ステップ進めたときの最大変位（L1, m）:")
        bad = []
        for k, d in sorted(disp.items(), key=lambda x: -x[1]):
            mark = "  ★ 1mm 超過" if d > THRESH else ""
            print(f"    {k:44s} {d:.6f}{mark}")
            if d > THRESH:
                bad.append(k)
        if bad:
            print(f"\n  → ロボットが何もしなくても {len(bad)} 個が 1mm を超える。")
            print("     方策の巧拙以前に、この判定は通過できない。")
        else:
            print("\n  → 静止時は全て 1mm 未満。衝突は方策の動作が原因。")
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    if len(sys.argv) > 1:
        probe(sys.argv[1])
    else:
        # 実測の衝突率と突き合わせられるよう、高い順・低い順から取る。
        # テクスチャ差し替え（_table_N / _tb_N）はアセットが別途要るので外す。
        import csv, json, re
        res = {t["task_name"]: t for t in json.load(
            open(R / "work/eval7/results/result_c500a05.json"))["tracks"][0]["tasks"]}
        rows = [(t["metrics"]["collision_rate"], t["success_rate"], n)
                for n, t in res.items() if not re.search(r"_(table|tb)_\d+", n)]
        rows.sort(reverse=True)
        pick = rows[:5] + rows[-4:]
        for c, s_, n in pick:
            print(f"\n########## 実測: 衝突 {c*100:.0f}% / 成功 {s_*100:.0f}% ##########")
            try:
                probe(n)
            except Exception as e:
                print(f"  ★ 失敗: {type(e).__name__}: {str(e)[:110]}")
