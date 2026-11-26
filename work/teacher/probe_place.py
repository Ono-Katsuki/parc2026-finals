"""10/20 診断用(scratchpad から移した)。使い方: venv/bin/python work/teacher/probe_place.py <課題>:<init 番号> ...。「置いたが述語が立たない」の中身: teacher_x の run_task をそのまま使い、pred_status の呼び出しごとに
置く物の位置・傾き・置き場(領域なら範囲内か・親と接触か / 物なら xy 距離 <3cm・高さの順・接触)を記録する。"""
import sys, json, random, os, re
from pathlib import Path
import numpy as np
sys.path.insert(0, "work/teacher")
import teacher_x as TX
import torch
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(TX.FIN))
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard(); sys.path.remove(str(TX.FIN))
_ps = TX.pred_status
rows = []
def ps(env, gs):
    r = _ps(env, gs)
    e = env.env if hasattr(env, "env") else env
    for (pred, x, f), ok in zip(gs, r):
        if pred not in ("on", "in"): continue
        bid = e.obj_body_id[x]; p = np.array(e.sim.data.body_xpos[bid]); q = np.array(e.sim.data.body_xquat[bid])
        tilt = np.degrees(np.arccos(np.clip(Rot.from_quat([q[1], q[2], q[3], q[0]]).apply([0, 0, 1])[2], -1, 1)))
        d = {"ok": bool(ok), "obj": np.round(p, 3).tolist(), "tilt": round(float(tilt), 1)}
        if f in e.object_sites_dict:
            so = e.object_sites_dict[f]; sp = e.sim.data.get_site_xpos(f); sm = e.sim.data.get_site_xmat(f)
            st = e.object_states_dict[f]; par = e.get_object(st.parent_name)
            d.update(kind="領域", site=np.round(sp, 3).tolist(), dxy=np.round(p[:2] - sp[:2], 3).tolist(),
                     under=bool(so.under(sp, sm, p)) if hasattr(so, "under") else None,
                     contact_parent=bool(e.check_contact(par, e.get_object(x))) if par is not None else None)
        else:
            sb = e.obj_body_id[f]; sp = np.array(e.sim.data.body_xpos[sb])
            d.update(kind="物", sup=np.round(sp, 3).tolist(), dxy_cm=round(float(np.linalg.norm(p[:2] - sp[:2])) * 100, 1),
                     z_order=bool(sp[2] <= p[2]), contact=bool(e.check_contact(e.get_object(f), e.get_object(x))))
        rows.append((pred, x, f, d))
    return r
TX.pred_status = ps
tasks = Path(os.environ.get("PROBE_TASKS", "work/t3_train")); meta = json.loads((tasks / "BENCH.json").read_text())
for name, j in [(s.split(":")[0], int(s.split(":")[1])) for s in sys.argv[1:]]:
    src = meta[name]["source"]; scene = TX.SCENE.match(src).group(1); lib = TX.load_scene_lib(scene)
    bddl = tasks / f"{name}.bddl"
    interest = set(re.search(r"\(:obj_of_interest(.*?)\)", bddl.read_text(), re.S).group(1).split())
    ip = Path(os.environ.get("PROBE_INIT", "work/t3_u55_train_init")) / f"{name}.pruned_init"
    inits = [np.asarray(x, np.float64) for x in torch.load(ip, weights_only=False)] if ip.exists() else TX.end_states(src)
    env = TX.make_env(bddl); gs = TX.goal_states(env); env.reset()
    env.sim.set_state_from_flattened(inits[j]); env.sim.forward()
    dim = env.robots[0].action_dim
    for _ in range(10):
        obs, _, _, _ = env.step(np.zeros(dim))
    rows.clear()
    ok, rec, why, log = TX.run_task(env, obs, dim, gs, interest, lib, 8, random.Random(0))
    print(f"\n== {name} init {j}: {'成功' if ok else '失敗'} {why} | {len(rec.acts)} step | {log}")
    for r_ in rows: print("   ", r_[0], r_[1], "→", r_[2], r_[3])
    env.close()
