#!/usr/bin/env python3
"""把持が全滅した物体について、**どこで失敗しているか**を切り分ける。

search_grasp.py は「持ち上がったか」しか記録しないので、全滅の理由が分からない。
3 つの症状は対処が全く違う:

    降下目標に届かない        → 経路が塞がれている（器の縁・柄・他の物体）
    届くが指が閉じ切る        → 狙う点が違う（半径・向き）
    挟むが持ち上がらない      → 滑る（把持力/接触点）
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_bal"))
    ap.add_argument("--object", required=True)
    ap.add_argument("--grid", default="wide", choices=["wide", "std"])
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from libero.libero.envs import OffScreenRenderEnv
    from scripted_pick_place import ScriptedPickPlace, Phase

    bp = next(p for p in sorted(Path(a.bddl_dir).glob(f"rev_{a.object}__*.bddl")))
    print(f"対象 {a.object} / {bp.stem[:70]}")
    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=64, camera_widths=64)
    obs = env.reset(); dim = env.robots[0].action_dim
    for _ in range(10): obs, _, _, _ = env.step(np.zeros(dim))
    base = np.asarray(env.sim.get_state().flatten()).copy()

    if a.grid == "wide":   # 柄・縁を広く探す
        cands = [{"r": r, "theta": th, "dz": dz, "yaw": th}
                 for r in (0.07, 0.10, 0.13)
                 for th in np.arange(0, 2 * np.pi, np.pi / 4)
                 for dz in (0.01, 0.04)]
    else:
        cands = [{"r": r, "theta": th, "dz": dz, "yaw": th}
                 for r in (0.0, 0.035, 0.055)
                 for th in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
                 for dz in (0.0, 0.03, 0.06)]

    rows = []
    for gp in cands:
        env.sim.set_state_from_flattened(base); env.sim.forward()
        env.env.timestep = 0; env.env.done = False
        obs, _, _, _ = env.step(np.zeros(dim))
        z0 = float(obs[f"{a.object}_pos"][2])
        pol = ScriptedPickPlace(grasp_pose=gp)
        miss = None; sep_close = None
        for t in range(200):
            ee = np.asarray(obs["robot0_eef_pos"]); op = np.asarray(obs[f"{a.object}_pos"])
            prev = pol.phase
            act = pol.act(ee, op, ee, obs.get("robot0_eef_quat"))
            if prev == Phase.DESCEND and pol.phase == Phase.GRASP:
                miss = float(np.linalg.norm(pol._grasp_ee_target(op) - ee))
            if prev == Phase.GRASP and pol.phase == Phase.LIFT:
                gq = np.asarray(obs["robot0_gripper_qpos"]); sep_close = float(abs(gq[0] - gq[1]))
            obs, _, d, _ = env.step(act)
            if d or pol.phase in (Phase.MOVE_ABOVE_TARGET, Phase.PLACE, Phase.RELEASE, Phase.DONE):
                break
        op = np.asarray(obs[f"{a.object}_pos"])
        rows.append({"r": gp["r"], "th": gp["theta"], "dz": gp["dz"],
                     "miss": miss if miss is not None else 9.9,
                     "sep": sep_close if sep_close is not None else -1,
                     "lift": float(op[2] - z0)})
    env.close()

    reach = [r for r in rows if r["miss"] < 0.02]
    grip = [r for r in reach if r["sep"] > 0.004]
    lift = [r for r in grip if r["lift"] > 0.02]
    print(f"\n{len(rows)} 通り")
    print(f"  降下目標に到達      {len(reach):3d}  （届かない = 経路が塞がれている）")
    print(f"  指の間に何かある    {len(grip):3d}  （0 なら狙う点が違う）")
    print(f"  実際に持ち上がった  {len(lift):3d}  （0 なら滑っている）")
    best = sorted(rows, key=lambda r: -r["lift"])[:6]
    print("\n 上昇量の上位")
    for r in best:
        print(f"   r={r['r']:.2f} th={r['th']:.2f} dz={r['dz']:.2f} "
              f"降下残={r['miss']:.3f} 指間={r['sep']:+.4f} 上昇={r['lift']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
