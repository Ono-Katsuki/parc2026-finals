#!/usr/bin/env python3
"""★ 11/10 夜 78 課題側の手本(teacher x = 人手の掴み方を借りた先生)から、掴む瞬間の手先の向きと物からのずれを採取する(測定専用)。
lite の規則は手先を回さない。手本は回している(フライパン +34〜67°・モカ −75°・本 −30°)→ 物の種類ごとに「物の向きから見た手先の yaw・掴む点」が揃うかを見る。
usage: harvest_yaw.py out.jsonl [課題名に含む語,…]   A・E 型だけ(init = 順方向の終わりの状態の番号、ずらし無しの手本だけ)"""
import glob, json, os, re, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
out = _av[1]; keys = _av[2].split(",") if len(_av) > 2 else []
D = {}
for d in sorted(glob.glob("work/pool_t3*")):
    if not os.path.isdir(d): continue
    for f in glob.glob(d + "/*.npz"):
        t = re.split(r"__", os.path.basename(f))[0].replace(".npz", "")
        if t[0] in "AE" and (not keys or any(k in t for k in keys)): D.setdefault(t, []).append(f)
BENCH = json.load(open("work/t3_train/BENCH.json")); n = 0
with open(out, "w") as fo:
    for t in sorted(D):
        bp = next((p for p in [Path("work/t3lite/gtr_bddl") / f"{t}.bddl", Path("work/t3_u55") / f"{t}.bddl"] if p.exists()), None)
        if bp is None: continue
        try:
            sc = M.Scene(bp, []); ends = M.TX().end_states(BENCH.get(t, {}).get("source", "")); sc.env.reset(); sim = sc.env.sim
            if not ends or sc.obj + "_main" not in sim.model.body_names: print("飛ばす", t, len(ends), flush=True); sc.env.close(); continue
            bid = sim.model.body_name2id(sc.obj + "_main"); P = {}
            for f in D[t]:
                z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
                if m.get("jitter") or "init" not in m or int(m["init"]) >= len(ends): continue
                j = int(m["init"])
                if j not in P:
                    sc.env.reset(); sim = sc.env.sim; bid = sim.model.body_name2id(sc.obj + "_main"); sim.set_state_from_flattened(ends[j]); sim.forward(); P[j] = (sim.data.body_xpos[bid].copy(), sim.data.body_xquat[bid].copy())   # wxyz
                op, oq = P[j]; Ro = Rt.from_quat([oq[1], oq[2], oq[3], oq[0]])
                for k in [k for k in z.files if k.startswith("action_")]:
                    a = z[k]; s = z["state_" + k[7:]]; g = a[:, 6]
                    if not (g > 0).any(): continue
                    i = int(np.argmax(g > 0)); i2 = min(i + 12, len(a) - 1)   # 閉じ終わり(持ち上げ直前)の手先
                    r0 = Rt.from_quat(s[0, 3:7]); r1 = Rt.from_quat(s[i2, 3:7]); e = (r1 * r0.inv()).as_euler("xyz", degrees=True)
                    fo.write(json.dumps({"task": t, "obj": sc.obj, "init": j, "file": f, "i": i, "n": len(a), "hand_yaw": float(e[2]), "hand_tilt": float(np.abs(e[:2]).max()), "obj_yaw": float(Ro.as_euler("xyz", degrees=True)[2]), "obj_tilt": float(np.degrees(np.arccos(np.clip(Ro.as_matrix()[2, 2], -1, 1)))),
                                         "off_w": [float(x) for x in s[i2, :3] - op], "off_o": [float(x) for x in Ro.inv().apply(s[i2, :3] - op)], "w": float(s[i2, 7]), "obj_z": float(op[2])}, ensure_ascii=False) + "\n"); fo.flush(); n += 1
            print(t, len(D[t]), "本 →", n, flush=True); sc.env.close()
        except Exception as ex: print("失敗", t, type(ex).__name__, str(ex)[:120], flush=True)
print("HARVEST_DONE", n)
