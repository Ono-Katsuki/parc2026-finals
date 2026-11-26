# 長いベンチ(1 ファイル 4 ep)の滑らかさを、全部の版で成功した ep の中央値で比べる(10/17)
import json, glob, math, sys, numpy as np
def L(*ds):
    r = {}
    for d in ds:
        for f in glob.glob(d + "/*.npz"):
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
            for i, e in enumerate(m["episodes"]):
                s = z[f"state_{i}"]; p = s[:, :3]; j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1)
                q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
                r[(m["task_id"], e["seed"])] = dict(ok=e["success"] and not e["collided"], aj=j.mean(), rj=math.sqrt((j ** 2).mean()), mx=j.max(),
                    opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(), sp=e.get("sparc") or np.nan, st=e["steps"])
    return r
B = "work/long_bench/"
for bench, runs in (("t2(R1)", {"素": ["work/ab_execK/eval_K8_t2"], "gvSS": [B + "eval_r1_gvss_t2"], "gvP1": [B + "eval_r1_gvp1_t2"]}),
                    ("t1r(R1)", {"素": [B + "eval_r1_base_t1r"], "gvSS": [B + "eval_r1_gvss_t1r"], "gvP1": [B + "eval_r1_gvp1_t1r", B + "eval_r1_gvp1_t1r_rest"]}),
                    ("t2(r2t1sel)", {"素": [B + "eval_t2sel_base_t2"], "gvSS": [B + "eval_t2sel_gvss_t2"], "gvP1": [B + "eval_t2sel_gvp1_t2"]})):
    R = {k: L(*v) for k, v in runs.items()}
    if not all(R.values()): print(bench, "未完"); continue
    keys = set.intersection(*(set(x) for x in R.values())); both = [k for k in keys if all(R[n][k]["ok"] for n in R)]
    print(f"{bench}: 対応 {len(keys)}、全版成功 {len(both)}、成功数 " + " / ".join(f"{n} {sum(R[n][k]['ok'] for k in keys)}" for n in R))
    for met, lab in (("aj", "平均 jerk"), ("rj", "RMS jerk"), ("mx", "最大 jerk"), ("opl", "姿勢経路"), ("sp", "SPARC"), ("st", "step")):
        print(f"   {lab:8s} " + "  ".join(f"{n} {np.nanmedian([R[n][k][met] for k in both]):.3f}" for n in R))
