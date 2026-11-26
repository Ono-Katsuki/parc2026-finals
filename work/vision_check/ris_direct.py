"""10/04 ユーザーの指示。RIS の成功例を
「標準姿勢へ戻ってから進む」「掴む前に進み具合が後退する」「掴み直し」で分け、出どころ別の割合を出す。"""
import glob, json, re, sys
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, "oft_gpu"); from rp_pick_tasks import base_of
fold = lambda b: re.sub(r"_moved$", "", b)
SAME = {"Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints", "Language Instructions"}
HF = "work/vision_check/hf_samples"
def eps(pats):
    for p in pats:
        for f in glob.glob(p + "/*.npz"):
            try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
            except Exception: continue
            for i, e in enumerate(m.get("episodes", [])):
                k = e.get("ep", i)
                if f"state_{k}" not in z.files: k = i
                if f"state_{k}" not in z.files or f"action_{k}" not in z.files: continue
                st = np.asarray(z[f"state_{k}"], np.float32)
                if st.ndim != 2 or st.shape[1] < 9 or len(st) < 20: continue
                yield m, e, st, np.asarray(z[f"action_{k}"], np.float32)
phase = lambda st: (np.abs(st[:, 7] - st[:, 8]) > 0.03).astype(int)
start = defaultdict(list); pts = defaultdict(list); prog = defaultdict(list)
for m, e, st, a in eps(["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_pi", "work/pool_mac_t12_pi_rb"]):
    if m["category"] not in SAME or (e.get("ris") or 0) or e.get("kick_steps") or not e.get("success"): continue
    b = fold(base_of(m["task_id"])); g = np.nonzero(a[:, 6] > 0)[0]; tc = int(g[0]) if len(g) else len(st)
    start[b].append(st[0, :3]); pts[b].append(st[:tc, :3]); prog[b].append(np.arange(tc) / max(tc, 1))
S0 = {b: np.median(v, 0) for b, v in start.items()}
TR = {b: (cKDTree(np.concatenate(pts[b])), np.concatenate(prog[b])) for b in pts if sum(len(x) for x in pts[b]) > 50}
def regrasp(a):
    s = np.where(a[:, 6] > 0, 1, -1); runs = []; st_ = 0
    for t in range(1, len(s) + 1):
        if t == len(s) or s[t] != s[st_]: runs.append((s[st_], t - st_)); st_ = t
    closes = [L for v, L in runs if v > 0 and L >= 4]; gaps = [L for k, (v, L) in enumerate(runs) if v < 0 and 0 < k < len(runs) - 1]
    return len(closes) >= 2 and any(x >= 4 for x in gaps)
POP = {"π 教師プール(pool_pi05 + dpo_data)": [f"{HF}/pool_pi05", "work/dpo_data"],
       "π 自身(mac_t12_pi)": ["work/pool_mac_t12_pi", "work/pool_mac_t12_pi_rb"],
       "R1 自身(mac_t12)": ["work/pool_mac_t12", "work/pool_mac_t12_rb"],
       "キック RIS(π)": [f"{HF}/pool_rp/pool_kick_ris"],
       "人手 RIS 再生(hrep_ris)": ["work/pool_hrep_ris"]}
print(f"{'出どころ(RIS の成功のみ)':30s} {'本数':>5s} {'始点のずれ中央':>12s} {'標準姿勢へ戻る':>12s} {'後退あり':>8s} {'掴み直し':>8s} {'どれも無し(まっすぐ)':>16s}")
for name, pats in POP.items():
    n = back = retr = rg = direct = 0; d0s = []
    for m, e, st, a in eps(pats):
        if m["category"] != "Robot Initial States" or not e.get("success"): continue
        b = fold(base_of(m["task_id"]))
        if b not in S0 or b not in TR: continue
        g = np.nonzero(a[:, 6] > 0)[0]; tc = int(g[0]) if len(g) else len(st)
        if tc < 15: continue
        n += 1; ee = st[:tc, :3]; d0 = float(np.linalg.norm(ee[0] - S0[b])) * 100; d0s.append(d0)
        dstart = np.linalg.norm(ee[: min(50, tc)] - S0[b], axis=1) * 100
        is_back = d0 > 2.5 and dstart.min() < 1.5
        tree, pg = TR[b]; _, ii = tree.query(ee); p = pg[ii]
        is_ret = any(p[t + 8] - p[t] < -0.05 for t in range(0, tc - 8, 2))
        is_rg = regrasp(a)
        back += is_back; retr += is_ret; rg += is_rg; direct += not (is_back or is_ret or is_rg)
    if n:
        print(f"{name:30s} {n:5d} {np.median(d0s):10.1f}cm {100*back/n:11.0f}% {100*retr/n:7.0f}% {100*rg/n:7.0f}% {100*direct/n:15.0f}%")
