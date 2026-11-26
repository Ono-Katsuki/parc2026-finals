#!/usr/bin/env python3
"""重ねた椀の上の 1 つだけを縁つまみで取れるかを、方策なしで見る(測定専用)。つまむ高さ(椀の原点から手先まで dz cm)と側(±y)を掃引。
   usage: rim_probe.py <bddl> <pruned_init> <上の椀の body> <下の椀の body> "<dz,dz,...>" [状態の上限=1]"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
env = TX.make_env(Path(_av[1])); env.reset(); S = torch.load(_av[2], weights_only=False); BN, BB = _av[3], _av[4]; DZ = [float(v) for v in _av[5].split(",")]; NMAX = int(_av[6]) if len(_av) > 6 else 1
R = 0.053; dim = env.robots[0].action_dim


def run(k, side, dz):
    env.reset(); m = env.sim.model; d = env.sim.data; bid = m.body_name2id(BN); bb = m.body_name2id(BB)
    env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward(); o = [None]
    for _ in range(10): o[0] = env.step(np.r_[np.zeros(dim - 1), -1.0])[0]
    B = d.body_xpos[bid].copy(); Bb = d.body_xpos[bb].copy(); n = [0]
    P0 = {kk: np.asarray(v).copy() for kk, v in o[0].items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk and BN[:-5] not in kk}
    tgt = B + np.r_[0, side * R, dz]; hov = B[2] + 0.17; mvb = [0.0]

    def step(p, g, vmax=1.0):
        e = np.asarray(o[0]["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax)
        o[0] = env.step(np.r_[v, 0, 0, 0, g].astype(np.float32))[0]; n[0] += 1; mvb[0] = max(mvb[0], float(np.sum(np.abs(d.body_xpos[bb] - Bb))))
        return np.asarray(o[0]["robot0_eef_pos"]), float(o[0]["robot0_gripper_qpos"][0])

    hp = np.r_[tgt[:2], hov]; e, w = step(hp, -1)
    for _ in range(80):
        e, w = step(hp, -1)
        if np.linalg.norm(e - hp) < 0.008: break
    zp = e[2]; still = 0
    for _ in range(70):
        e, w = step(np.r_[tgt[:2], max(tgt[2], e[2] - 0.03)], -1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
        if e[2] <= tgt[2] + 0.004 or still >= 5: break
    stop = e.copy(); m0 = mvb[0]
    for _ in range(15): e, w = step(e, 1)
    z0 = float(d.body_xpos[bid][2]); wc = w; m1 = mvb[0]
    for _ in range(40):
        e, w = step(np.r_[e[:2], min(hov, e[2] + 0.03)], 1, vmax=0.6)
        if e[2] >= hov - 0.01: break
    rise = float(d.body_xpos[bid][2]) - z0; rb = float(d.body_xpos[bb][2] - Bb[2]); mv = max([float(np.sum(np.abs(np.asarray(o[0][kk]) - v))) for kk, v in P0.items()] or [0.0])
    print(f"  #{k} 側 {side:+.0f} dz {dz * 100:.1f} | 上の椀 z {B[2]:.3f} 下の椀 z {Bb[2]:.3f}(差 {100 * (B[2] - Bb[2]):.1f}cm・水平 {100 * np.linalg.norm(B[:2] - Bb[:2]):.1f}cm)| 止まり +{100 * (stop[2] - B[2]):.1f}cm 閉じた幅 {wc:.4f} | 上の椀 {rise * 100:+.1f}cm 下の椀の動き 降り {m0 * 1000:.1f} 閉じ {m1 * 1000:.1f} 上げ {mvb[0] * 1000:.1f}mm(高さ {rb * 100:+.1f}cm) ほか最大 {mv * 1000:.1f}mm {'✔' if rise > 0.05 and mvb[0] < 0.001 else '✗'}", flush=True)


for k in range(min(NMAX, len(S))):
    for side in (-1.0, 1.0):
        for dz in DZ: run(k, side, dz / 100)
print("RIM_PROBE_DONE")
