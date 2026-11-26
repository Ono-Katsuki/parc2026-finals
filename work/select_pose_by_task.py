#!/usr/bin/env python3
"""把持姿勢を **タスク全体の成功** で選び直す。

## なぜ
探索の判定は「単独で 2cm 持ち上がるか」だけで、目的（done かつ衝突なし）とずれていた。
把持だけを最適化した結果:
    衝突棄却  3% → 11%   （回転しない姿勢は指の向きが斜めで周囲に当たる）
    運んだが置けず 51%    （握り方が悪く運搬・設置の姿勢が崩れる）
    タスク成功 13%

全候補の結果は gpy_dump*.json に保存済みなので、**上位候補だけを
タスク全体（300step・設置まで・衝突判定込み）で評価し直す**。再探索は不要。

選択順: ①タスク成功数 ②実効回転角が小さい ③持ち上げ量
"""
from __future__ import annotations
import argparse, json, math, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
FIN = Path.home() / "dev/PARC2026_final"
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(FIN))


def eff_rot(y: float) -> float:
    return abs((float(y) + math.pi / 2) % math.pi - math.pi / 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="work/gpy_dump")
    ap.add_argument("--bddl-dir", default="work/t3_bal")
    ap.add_argument("--out", default="work/grasp_poses_task.json")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--n-task", type=int, default=2)
    ap.add_argument("--shard", default="")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv
    from scripted_pick_place import ScriptedPickPlace

    dump = {}
    for i in range(8):
        f = Path(f"{a.dumps}{i}.json")
        if f.exists():
            dump.update(json.loads(f.read_text()))
    kinds = sorted(dump)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        kinds = kinds[i::n]
    print(f"対象 {len(kinds)} 型 / 各 上位{a.top_k}候補 × {a.n_task}タスク", flush=True)

    # 型 -> その型の BDDL
    by_kind = {}
    for p in sorted(Path(a.bddl_dir).glob("*.bddl")):
        m = re.match(r"rev_([a-z0-9_]+?)__([a-z0-9_]+?)__", p.stem)
        if m:
            by_kind.setdefault(f"{m.group(1)}__{m.group(2)}", []).append(p)

    table = {}
    outp = Path(a.out)
    if outp.exists():
        table = json.loads(outp.read_text())

    for ki, kind in enumerate(kinds, 1):
        if kind in table:
            continue
        cands = [c for c in dump[kind] if any(v > 0 for v in c["lifts"])]
        cands.sort(key=lambda c: (round(eff_rot(c["yaw"]), 3),
                                  -sum(1 for v in c["lifts"] if v > 0),
                                  -sum(c["lifts"])))
        cands = cands[:a.top_k]
        bps = by_kind.get(kind, [])[:a.n_task]
        if not cands or not bps:
            print(f"[{ki}/{len(kinds)}] {kind[:44]} 候補かタスクが無い"); continue
        obj = kind.split("__")[0]
        best, best_key = None, (-1, 1e9)
        for c in cands:
            gp = {k: c[k] for k in ("r", "theta", "dz", "yaw")}
            n_ok = 0
            for bp in bps:
                text = bp.read_text()
                gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S)
                gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1))
                if not gm: continue
                _o, region = gm[0]
                ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
                try:
                    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=64,
                                             camera_widths=64)
                except Exception:
                    continue
                obs = env.reset(); dim = env.robots[0].action_dim
                for _ in range(10): obs, _, _, _ = env.step(np.zeros(dim))
                try:
                    tgt = np.asarray(env.sim.data.get_site_xpos(region)).copy()
                except Exception:
                    env.close(); continue
                init = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                        if k.endswith("_pos") and not k.startswith("robot0")
                        and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
                done = False
                for place_dz in (0.02, 0.06):
                    pol = ScriptedPickPlace(grasp_pose=gp, place_dz=place_dz)
                    env.env.timestep = 0; env.env.done = False
                    disp = {}
                    for t in range(300):
                        ee = np.asarray(obs["robot0_eef_pos"])
                        op = np.asarray(obs.get(f"{_o}_pos", ee))
                        act = pol.act(ee, op, tgt, obs.get("robot0_eef_quat"))
                        obs, _, done, _ = env.step(act.astype(np.float64))
                        for n_, p0 in init.items():
                            cur = obs.get(n_ + "_pos")
                            if cur is None: continue
                            d = float(np.sum(np.abs(np.asarray(cur) - p0)))
                            if d > disp.get(n_, 0.0): disp[n_] = d
                        if done: break
                    if done and not any(v > 0.001 for v in disp.values()):
                        break
                    done = False
                    obs = env.reset()
                    for _ in range(10): obs, _, _, _ = env.step(np.zeros(dim))
                env.close()
                n_ok += int(done)
            key = (n_ok, -round(eff_rot(c["yaw"]), 3))
            if key > best_key:
                best, best_key = c, key
        if best is not None:
            b = {k: best[k] for k in ("r", "theta", "dz", "yaw")}
            b["task_ok"] = best_key[0]; b["n_task"] = len(bps)
            b["eff_rot"] = round(eff_rot(b["yaw"]), 3)
            table[kind] = b
            print(f"[{ki}/{len(kinds)}] {kind[:40]:40s} 成功 {b['task_ok']}/{b['n_task']} "
                  f"r={b['r']:.3f} th={b['theta']:.2f} dz={b['dz']:.2f} 回転={b['eff_rot']:.2f}",
                  flush=True)
        outp.write_text(json.dumps(table, indent=1, ensure_ascii=False))
    print(f"→ {outp}  {len(table)} 型")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
