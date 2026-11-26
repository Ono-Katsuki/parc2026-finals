#!/usr/bin/env python3
"""★ 11/16 視点の摂動(LIBERO-plus の _view_h_v_s_er_ev)つきの正面の画と、そのときの本当のカメラ行列を量産する。
   視点を当てる小さなモデル(cam_net.py)の学習用。環境は 1 回作り、カメラの位置・向きだけ書き換えて撮る(作り直さない)。
   usage: cam_gen.py <出力の置き場> <分割 k/n> [1 場面あたりの枚数=30]   印 CAMGEN_DONE"""
import os, sys, re, json, random, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm
from libero.libero.envs.problems.libero_kitchen_tabletop_manipulation import rotate_around_y, rotate_around_z, scale_distance_from_pivot
def pose(p0, q0, h, v, s, er, ev):   # _setup_camera と同じ手順・同じ丸め
    r4 = lambda x: [round(float(t), 4) for t in x]; p, q = list(p0), list(q0)
    if v: a = rotate_around_y(original_quat=q, original_pos=p, degrees=int(v)); p, q = r4(a["new_pos"]), r4(a["new_quat"])
    a = rotate_around_z(original_quat=q, original_pos=p, degrees=int(h)); p, q = r4(a["new_pos"]), r4(a["new_quat"])
    if s != 100: p = r4(scale_distance_from_pivot(original_quat=q, original_pos=p, scale_factor=s / 100)["new_pos"])
    if er: q = r4(rotate_around_z(original_quat=q, degrees=int(er))["new_quat"])
    if ev: q = r4(rotate_around_y(original_quat=q, degrees=int(ev))["new_quat"])
    return p, q
def draw(r):   # 池(436 種)の 4 つの型の割合に合わせ、値は範囲の中の整数。1 割は素、1 割は型の重ね
    u = r.random(); h = v = er = ev = 0; s = 100
    if u < .10: pass
    elif u < .36: h = r.choice([-1, 1]) * r.randint(1, 75)
    elif u < .64: h = r.choice([-1, 1]) * r.randint(1, 75); v = 15
    elif u < .80: s = r.randint(115, 200)
    elif u < .92: er = 2 * r.randint(-5, 5); ev = 2 * r.randint(-5, 5)
    else: h = r.randint(-75, 75); v = r.choice([0, 15]); s = r.randint(100, 200); er = 2 * r.randint(-5, 5); ev = 2 * r.randint(-5, 5)
    return h % 360, v, s, er % 360, ev % 360
if __name__ == "__main__":
    out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); k, n = [int(t) for t in _av[2].split("/")]; NV = int(_av[3]) if len(_av) > 3 else 30
    sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, _ = TX.vis_pool()
    B = sorted(Path("work/t3_train").glob("*.bddl"))[k::n]; tmp = Path(os.environ.get("CAMGEN_TMP", "/tmp/t3camgen")); tmp.mkdir(exist_ok=True)
    LC = {}
    for bp in B:
        r = random.Random(bp.stem + os.environ.get("CAMSEED", "")); txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1))
        for vi in range(int(os.environ.get("NVIS", 2))):   # 0: 素の見た目 / 1〜: 照明か背景の変種
            f = out / f"{bp.stem[:120]}__{vi}.npz"
            if f.exists(): continue
            src = bp
            if os.environ.get("CAMLIGHT") and not vi: continue   # ★ 11/18 照明の変種を全部なめる版(素は作らない)
            while os.environ.get("CAMLIGHT") and __import__("shutil").disk_usage(str(Path.home())).free < 2.5e9: __import__("time").sleep(60)   # 空きが減ったら待つ(通しと重なったときの守り)
            if vi and fam and probs.get(fam.group(1)):
                q = r.choice(sorted(probs[fam.group(1)]))
                if os.environ.get("CAMLIGHT"):   # 部屋ごとの照明の一覧を順に回す(全重ねの部屋違い 7/30 は居間の未見の照明だった)
                    LL = sorted(x for x in probs[fam.group(1)] if "light" in x.lower()); LC[fam.group(1)] = LC.get(fam.group(1), k * len(LL) // n) + 1; q = LL[LC[fam.group(1)] % len(LL)]
                src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1))
            try:
                sc = M.Scene(src) if src is bp else M.Scene(src, inits=None); 
                if src is not bp: sc.ends = M.TX().end_states(json.load(open("work/t3_train/BENCH.json")).get(bp.stem, {}).get("source", "")) if bp.stem[:1] in "AE" else []
                sc.reset(vi); sim = sc.env.sim; cid = sim.model.camera_name2id("agentview"); p0 = sim.model.cam_pos[cid].copy(); q0 = sim.model.cam_quat[cid].copy()
            except Exception as e: print("  作れない", bp.stem[:60], type(e).__name__, str(e)[:80], flush=True); continue
            I, V, C = [], [], []
            for j in range(NV):
                v = draw(r) if j else (0, 0, 100, 0, 0); p, q = pose(p0, q0, *v); sim.model.cam_pos[cid] = p; sim.model.cam_quat[cid] = q; sim.forward()
                o = sc.env.env._get_observations(force_update=True); I.append(np.asarray(o["agentview_image"]).copy()); V.append(v); C.append(gcm(sim, "agentview", 128, 128))
            pos = {kk[:-4]: np.asarray(sc.o[kk]).tolist() for kk in sc.o if kk.endswith("_pos") and not kk.startswith("robot0") and not kk.endswith("_to_robot0_eef_pos")}
            np.savez_compressed(f, image=np.stack(I), view=np.array(V), cm=np.stack(C), meta=json.dumps(dict(task=bp.stem, vis=vi, q=(q if vi and src is not bp else ''), p0=p0.tolist(), q0=q0.tolist(), pos=pos, eef=np.asarray(sc.o["robot0_eef_pos"]).tolist())))
            sc.env.close(); print(bp.stem[:70], vi, len(I), flush=True)
    print("CAMGEN_DONE")
