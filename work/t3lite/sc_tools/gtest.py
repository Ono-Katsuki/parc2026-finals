import sys, numpy as np
sys.path.insert(0, "."); import policy_server as PS
C = [c for c in vars(PS).values() if isinstance(c, type) and hasattr(c, "_guard")][0]
def traj(stop):   # 開 30 step → 閉じる(3mm/step)→ stop で止まる 40 step
    w = [.04] * 30; x = .04
    while x - .003 > stop: x -= .003; w.append(x)
    return np.array(w + [stop] * 40), 30
for sg in (0, .0003, .001, .003):
    for stop in (.012, .037, .0393, 0.0):
        rs = np.random.default_rng(1); det = []; errs = []; fp = 0
        for trial in range(20):
            W, ts = traj(stop); p = object.__new__(C); p.reset("")
            first = None
            for t, w in enumerate(W):
                q = np.array([1.0, 0, 0, 0]) + rs.normal(0, sg, 4) if sg else np.array([1.0, 0, 0, 0])
                g = np.array([w, -w]) + (rs.normal(0, sg, 2) if sg else 0)
                o = p._guard({"robot0_eef_quat": q, "robot0_gripper_qpos": g, "robot0_eef_pos": np.array([0, 0, 1.0])})
                wf = float(o["robot0_gripper_qpos"][0]); lim = .0396 - p.gm
                if p.nz:
                    hf = p.gdw is not None and ((abs(p.gdw) < 2e-4 and wf > .002) if wf < .03 else (wf < lim and -1.5e-4 < p.gdw <= 2e-5))
                    if t < ts and hf: fp += 1
                    if t >= ts and hf and first is None: first = t - ts
                    if t >= len(W) - 20: errs.append(wf - w)
                if t == ts - 1: p.gcmd, p.gn = 1.0, 0
            det.append(first)
        nd = sum(d is None for d in det); dd = [d for d in det if d is not None]
        print(f"σ {sg} 止まる幅 {stop*1000:.1f}mm: 検出 {p.nz} 持ち判定まで 中央 {np.median(dd) if dd else None} step(止まるまで {int((.04-stop)/.003)} step)・判定なし {nd}/20・開いている間の誤判定 {fp} step・静止時の幅の誤差 RMS {1000*np.sqrt(np.mean(np.square(errs))) if errs else 0:.2f}mm")
