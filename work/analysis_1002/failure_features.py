"""収集ログの全エピソードから失敗の要因分析用の特徴量を抜く(10/02、ユーザーの指示)。
state = [eef xyz, quat 4, gripper qpos 2]、action[:, 6] > 0 = 閉じる。エピソードは done でだけ 300 step 前に終わる → steps < max_steps は「課題は達成」。"""
import json, re, sys, os
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
fold = lambda t: re.sub(r"_moved$", "", base_of(t))
out = []
for p in ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_pi", "pool_mac_t12_pi_rb"]:
    for f in sorted((R / "work" / p).glob("*.npz")):
        try:
            d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
        except Exception:
            continue
        who = "R1" if "f5rep27000" in m.get("model_path", "") else "pi"
        for i, e in enumerate(m["episodes"]):
            try:
                st = np.asarray(d[f"state_{i}"], np.float64); a = np.asarray(d[f"action_{i}"], np.float64)
            except Exception:
                continue
            ee = st[:, :3]; g = a[:, 6] > 0
            closes = np.nonzero(g[1:] & ~g[:-1])[0] + 1
            if g[0]: closes = np.r_[0, closes]
            sp = np.linalg.norm(np.diff(ee, axis=0), axis=1) if len(ee) > 1 else np.zeros(1)
            still = sp < 0.0005
            run = best = 0
            for s_ in still[10:]:
                run = run + 1 if s_ else 0; best = max(best, run)
            fc = int(closes[0]) if len(closes) else -1
            lift = 0.0
            if fc >= 0:
                closed_after = np.nonzero(g[fc:])[0] + fc
                lift = float(ee[closed_after, 2].max() - ee[fc, 2]) if len(closed_after) else 0.0
            out.append({"who": who, "task": m["task_id"], "cat": m["category"], "base": fold(m["task_id"]),
                        "file": f.name, "ep": i, "succ": bool(e["success"]), "coll": bool(e["collided"]),
                        "steps": int(e["steps"]), "max_steps": int(m.get("max_steps", 300)), "disp": float(e.get("max_disp") or 0.0),
                        "n_close": int(len(closes)), "first_close": fc, "ee_close": ee[fc].round(4).tolist() if fc >= 0 else None,
                        "ee0": ee[0].round(4).tolist(), "lift": round(lift, 4), "still_max": int(best),
                        "path": float(sp.sum()), "g_end": float(st[-1, 7] - st[-1, 8]) if st.shape[1] >= 9 else None})
(R / "work/analysis_1002/ep_features.json").write_text(json.dumps(out))
print(len(out), "episodes")
