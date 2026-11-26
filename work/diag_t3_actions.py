#!/usr/bin/env python3
"""10/08 診断: 学習の手本と同じ初期状態から方策を動かし、最初の数十 step の行動を手本と並べる(「効かないときはモデルの出力を先に見る」)。
手本 = pool_t3x2 の <task>__i0.npz(終わりの状態 0、ずらし・変種なし)。teacher_x と同じく 10 step 静止の後から比べる。
    python work/diag_t3_actions.py --server http://127.0.0.1:8021 --n 4 --steps 40
"""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
FIN = Path.home() / "dev/PARC2026_final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    sys.path.insert(0, str(FIN))
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work/teacher"))
    _argv = sys.argv; sys.argv = [sys.argv[0]]
    import teacher_x as TX
    sys.argv = _argv
    from pipeline.remote_policy import RemotePolicyClient
    pol = RemotePolicyClient(server_url=a.server, timeout_sec=180)
    meta = json.load(open(R / "work/t3_train/BENCH.json"))
    demos = sorted(glob.glob(str(R / "work/pool_t3x2/A_*__i0.npz")))[: a.n]
    for f in demos:
        z = np.load(f); m = json.loads(str(z["meta"])); task = m["task_id"]; da = z["action_0"]
        env = TX.make_env(R / f"work/t3_train/{task}.bddl"); ends = TX.end_states(meta[task]["source"])
        env.reset(); env.sim.set_state_from_flattened(ends[0]); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        pol.reset(instruction=m["instruction"], seed=42)
        pa = []
        for t in range(min(a.steps, len(da))):
            act = np.asarray(pol.get_action(obs), np.float64); pa.append(act)
            obs, _, _, _ = env.step(act)
        pa = np.array(pa); n = len(pa); dd = da[:n]
        cos = [float(np.dot(pa[i, :3], dd[i, :3]) / (np.linalg.norm(pa[i, :3]) * np.linalg.norm(dd[i, :3]) + 1e-9)) for i in range(n)]
        print(f"\n== {task[:60]}\n  指示: {m['instruction']}")
        for i in range(0, n, 8):
            print(f"  t{i:3d} 手本 {np.round(dd[i,:3],2)} g{dd[i,6]:+.0f} | 方策 {np.round(pa[i,:3],2)} g{pa[i,6]:+.0f} | 並進の向きの cos {cos[i]:+.2f}")
        print(f"  並進の向きの cos 平均 {np.mean(cos):+.2f}(1 = 同じ向き、0 = 無関係、-1 = 逆)")
        env.close()


if __name__ == "__main__":
    main()
