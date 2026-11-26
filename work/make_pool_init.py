#!/usr/bin/env python3
"""生成した逆転タスクに、公式と同じ形式の `.pruned_init` を作る(2026-09-09)。

公式 `compe/t3/assets/init_files/libero_t3/*.pruned_init` は (50, 84) の
flatten 済み sim 状態。rollout は reset 直後にこれを流し込み、zero を 10 step
踏んでから測り始める。**pruned** の名の通り、成立しない初期状態は捨ててある。

ここでも同じ選別をする:
  * zero を 10 step 踏んだあと、さらに 20 step 静止させて
    - 対象外の物体が 1mm 超動かない  (公式の衝突ゲートで即死する配置を捨てる)
    - 対象物が 5cm 超落ちない        (holder に載っていない配置を捨てる)
    - done が立たない                (最初から成立している配置を捨てる)

使い方:
  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/make_pool_init.py \
      --dir work/t3_pool --out work/t3_pool_init --inits 20
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R)); sys.path.insert(0, str(Path.home() / "dev/PARC2026_final"))

MOVE_TOL = 0.001
FALL_TOL = 0.05


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(R / "work/t3_pool"))
    ap.add_argument("--out", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--inits", type=int, default=20, help="1 タスクあたり残す初期状態の数")
    ap.add_argument("--tries", type=int, default=0, help="試行回数(既定 inits の 2.5 倍)")
    ap.add_argument("--only", default="", help="stem の部分一致(カンマ区切り)")
    a = ap.parse_args()
    import os; os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bddls = sorted(Path(a.dir).glob("*.bddl"))
    if a.only:
        pats = [s.strip() for s in a.only.split(",") if s.strip()]
        bddls = [p for p in bddls if any(s in p.stem for s in pats)]
    tries = a.tries or int(a.inits * 2.5)
    print(f"{len(bddls)} タスク × 最大 {tries} 試行 → 各 {a.inits} 本", flush=True)
    summary = {}
    for i, bp in enumerate(bddls, 1):
        dst = out / f"{bp.stem}.pruned_init"
        if dst.exists():
            print(f"[{i}] 済み {bp.stem[:50]}", flush=True); continue
        text = bp.read_text()
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
        gm = re.search(r"\(:goal.*?\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", text, re.S)
        obj = gm.group(1) if gm else ""
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128)
        except Exception as e:
            print(f"[{i}] ✗ env {type(e).__name__} {bp.stem[:44]}", flush=True)
            summary[bp.stem] = 0; continue
        keep = []
        for t in range(tries):
            if len(keep) >= a.inits:
                break
            obs = env.reset()
            state = np.asarray(env.sim.get_state().flatten(), np.float64).copy()
            dim = env.robots[0].action_dim
            done = False
            for _ in range(10):
                obs, _, done, _ = env.step(np.zeros(dim))
            base = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                    if k.endswith("_pos") and not k.startswith("robot0")
                    and not k.endswith("_to_robot0_eef_pos")}
            for _ in range(20):
                obs, _, done, _ = env.step(np.zeros(dim))
            if done:
                continue
            bad = False
            for n, p0 in base.items():
                c = obs.get(n + "_pos")
                if c is None: continue
                d = float(np.sum(np.abs(np.asarray(c) - p0)))
                if n in ooi:
                    if n == obj and d > FALL_TOL: bad = True
                elif d > MOVE_TOL:
                    bad = True
                if bad: break
            if not bad:
                keep.append(state)
        env.close()
        summary[bp.stem] = len(keep)
        if keep:
            import torch
            torch.save(np.stack(keep), dst)
        print(f"[{i}/{len(bddls)}] {'✓' if keep else '✗'} {bp.stem[:46]:48} {len(keep):2}/{tries}", flush=True)
    (out / "INIT_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    got = [k for k, v in summary.items() if v > 0]
    print(f"\n★ 初期状態を作れた {len(got)}/{len(summary)} タスク "
          f"(合計 {sum(summary.values())} 本)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
