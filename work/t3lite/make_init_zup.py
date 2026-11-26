#!/usr/bin/env python3
"""★ 11/12 公式の置き方の init を作る: 対象物を「体の z 軸が上 + yaw」で置き直す。
   公式の配布 init のスープ缶は体の z 軸が上・yaw 0(= 缶は横倒しで軸が世界 y 向き)。順方向の終わりの状態(work/t3_gtr_init_h)は
   缶・瓶が体の y 軸を上にして立っている → 学習・ベンチに横倒しが 1 本も無かった。ここでは土台(順方向の終わりの状態・ホーム始まり)の
   対象物だけを置き直し、公式と同じ手順(reset → 注入 → 静止 10 step を基準 → 40 step)で検証して保存する。
   提出物には入らない(手本作り)。
   usage: make_init_zup.py --out work/t3_gtr_init_z [--tasks 部分一致,…] [--n 12] [--rand .34]"""
import argparse, os, re, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path.home() / "dev/PARC2026_final"))
os.environ.setdefault("MUJOCO_GL", "glfw")
ap = argparse.ArgumentParser(); ap.add_argument("--bddl-dir", default=str(R / "work/t3lite/gtr_bddl")); ap.add_argument("--base-dir", default=str(R / "work/t3_gtr_init_h")); ap.add_argument("--out", default=str(R / "work/t3_gtr_init_z"))
ap.add_argument("--tasks", default=""); ap.add_argument("--n", type=int, default=12); ap.add_argument("--tries", type=int, default=60); ap.add_argument("--xy", type=float, default=.013); ap.add_argument("--rand", type=float, default=.34, help="yaw を全周の乱数にする割合(残りは 0 ± 3°)"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--all", action="store_true", help="既に z 上の物も置き直す"); a = ap.parse_args()
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard()
from libero.libero.envs import OffScreenRenderEnv
import mujoco
def tilt(q): w, x, y, z = q; return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
def lowest(sim, bid):   # 物の一番低い点(メッシュの頂点から)
    m = sim.model; d = sim.data; lo = 9.9; kids = {bid}
    for b in range(m.nbody):
        if m.body_parentid[b] in kids: kids.add(b)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in kids: continue
        Rm = np.asarray(d.geom_xmat[g]).reshape(3, 3); p = np.asarray(d.geom_xpos[g])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]; v = np.asarray(m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]); lo = min(lo, float((v @ Rm[2] + p[2]).min()))
        else: lo = min(lo, float(p[2] - np.abs(Rm[2] * m.geom_size[g]).sum()))
    return lo
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(a.seed); pats = [t for t in a.tasks.split(",") if t]
for bp in sorted(Path(a.bddl_dir).glob("*.bddl")):
    if pats and not any(t in bp.stem for t in pats): continue
    ip = Path(a.base_dir) / f"{bp.stem}.pruned_init"
    if not ip.exists(): continue
    text = bp.read_text(); gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S); tg = [g[0] for g in re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1))] if gr else []
    if len(tg) != 1: continue
    t = tg[0]; ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split()); bases = np.asarray(torch.load(ip, weights_only=False), np.float64)
    try: env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128)
    except BaseException as e: print("環境失敗", bp.stem[:60], type(e).__name__, flush=True); continue
    env.reset(); sim = env.sim; dim = env.robots[0].action_dim
    try: s0 = sim.model.get_joint_qpos_addr(f"{t}_joint0")[0]; v0, v1 = sim.model.get_joint_qvel_addr(f"{t}_joint0"); bid = sim.model.body_name2id(f"{t}_main")
    except Exception: print("関節無し", bp.stem[:60], flush=True); env.close(); continue
    tl = float(np.median([tilt(b[1 + s0 + 3:1 + s0 + 7]) for b in bases]))
    if tl < 20 and not a.all: print(f"- 既に z 上(傾き {tl:.0f}°) {bp.stem[:70]}", flush=True); env.close(); continue
    keep = []; st = dict(done=0, moved=0, other=0, tilt=0, far=0)
    for tr in range(a.tries):
        if len(keep) >= a.n: break
        b = bases[tr % len(bases)].copy(); env.reset(); sim = env.sim; sim.set_state_from_flattened(b); sim.forward(); p = np.asarray(sim.data.qpos[s0:s0 + 3]).copy(); lo0 = lowest(sim, bid)
        yaw = rng.uniform(-np.pi, np.pi) if rng.random() < a.rand else np.radians(rng.uniform(-3, 3)); q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        sim.data.qpos[s0 + 3:s0 + 7] = q; sim.forward(); lo1 = lowest(sim, bid); anc = p[:2] + rng.uniform(-a.xy, a.xy, 2)
        sim.data.qpos[s0:s0 + 2] = anc; sim.data.qpos[s0 + 2] = p[2] + (lo0 - lo1) + .01; sim.data.qvel[v0:v1] = 0; sim.forward(); done = False
        for _ in range(60): o, _, done, _ = env.step(np.zeros(dim))
        if done: st["done"] += 1; continue
        s2 = np.asarray(sim.get_state().flatten(), np.float64).copy(); env.reset(); sim = env.sim; sim.set_state_from_flattened(s2); sim.forward()
        for _ in range(10): o, _, done, _ = env.step(np.zeros(dim))
        s3 = np.asarray(sim.get_state().flatten(), np.float64).copy(); p0 = {k[:-4]: np.asarray(o[k]).copy() for k in o if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos")}
        for _ in range(40): o, _, done, _ = env.step(np.zeros(dim))
        if done: st["done"] += 1; continue
        bad = None
        for n, pp in p0.items():
            dd = float(np.linalg.norm(np.asarray(o[n + "_pos"]) - pp))
            if n == t and dd > .003: bad = "moved"; break
            if n != t and n not in ooi and dd > .001: bad = "other"; break
        qn = np.asarray(sim.data.qpos[s0 + 3:s0 + 7]); pn = np.asarray(sim.data.qpos[s0:s0 + 3])
        if bad is None and tilt(qn) > 10: bad = "tilt"
        if bad is None and np.linalg.norm(pn[:2] - anc) > .04: bad = "far"
        if bad: st[bad] += 1; continue
        keep.append(s2)   # 注入する状態 = 静定後(公式と同じく、注入 → 静止 10 step が基準)
    if keep: torch.save(np.stack(keep), out / f"{bp.stem}.pruned_init")
    print(f"{'✓' if len(keep) >= a.n else '△' if keep else '✗'} {len(keep)}/{a.n} 元の傾き {tl:.0f}° 外れ {st} {bp.stem[:70]}", flush=True); env.close()
print("ZUP_DONE", flush=True)
