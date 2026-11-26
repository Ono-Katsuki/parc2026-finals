"""10/04 ユーザーの指示。
学習サンプル(10 step ごと)のうち「正しい経路から 2〜7cm ずれていて、次の 8 step(OFT が予測する長さ)でずれが 5mm 以上縮む」=戻す手本を、
R1 の RIS(π)・キック(押されている区間は学習と同じく ±1 チャンク除外)・人手の RIS 再生で 1 本あたりに数える。
正しい経路 = Mac の R1 自身・π 自身の成功例(視覚 4 カテゴリ + 言葉、RIS もキックも無し)の手先の点群(グリッパの開閉で層別)、ずれ = 最近傍距離。"""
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
                if f"state_{k}" not in z.files: continue
                st = np.asarray(z[f"state_{k}"], np.float32)
                if st.ndim != 2 or st.shape[1] < 9 or len(st) < 20: continue
                yield m, e, st
phase = lambda st: (np.abs(st[:, 7] - st[:, 8]) > 0.03).astype(int)
mani = defaultdict(lambda: {0: [], 1: []}); prog = defaultdict(lambda: {0: [], 1: []})
for m, e, st in eps(["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_pi", "work/pool_mac_t12_pi_rb"]):
    if m["category"] not in SAME or (e.get("ris") or 0) or e.get("kick_steps") or not e.get("success"): continue
    b = fold(base_of(m["task_id"])); ph = phase(st)
    for p in (0, 1):
        idx = np.nonzero(ph == p)[0]; mani[b][p].append(st[idx, :3]); prog[b][p].append(idx / max(len(st) - 1, 1))
trees = {b: {p: (cKDTree(np.concatenate(v[p])) if v[p] and sum(len(x) for x in v[p]) > 20 else None) for p in (0, 1)} for b, v in mani.items()}
PROG = {b: {p: (np.concatenate(v[p]) if v[p] else None) for p in (0, 1)} for b, v in prog.items()}
def dev(b, st):
    T = trees.get(b)
    if T is None: return None
    ph = phase(st); d = np.full(len(st), np.nan); pr = np.full(len(st), np.nan)
    for p in (0, 1):
        if T[p] is None: continue
        idx = np.nonzero(ph == p)[0]
        if len(idx):
            dd, ii = T[p].query(st[idx, :3]); d[idx] = dd * 100; pr[idx] = PROG[b][p][ii]
    return d, pr
POPS = {"R1 の RIS(π、pool_pi05 + dpo_data)": ([f"{HF}/pool_pi05", "work/dpo_data"], "Robot Initial States"),
        "キック(π、RIS 以外の 3 カテゴリ)": ([f"{HF}/pool_rp/pool_kick_camera", f"{HF}/pool_rp/pool_kick_noise", f"{HF}/pool_rp/pool_kick_background"], None),
        "キック(π、RIS 始点 + キック)": ([f"{HF}/pool_rp/pool_kick_ris"], None),
        "人手の RIS 再生(寄せ+再生)": (["work/pool_hrep_ris"], "Robot Initial States"),
        "参考: R1 データの照明・背景など(ずれ無し)": (["work/dpo_data", f"{HF}/pool_pi05"], "SAME")}
print(f"{'データ':34s} {'本数':>5s} {'戻す手本/本':>10s} {'うち進みながら':>12s} {'うち下がって':>10s} {'進みながらの割合':>14s}")
for name, (pats, cat) in POPS.items():
    n = S = D = C = CP = CB = 0; dmeds = []
    for m, e, st in eps(pats):
        if not e.get("success"): continue
        if cat == "SAME":
            if m["category"] not in SAME or (e.get("ris") or 0): continue
        elif cat and m["category"] != cat: continue
        b = fold(base_of(m["task_id"])); r_ = dev(b, st)
        if r_ is None: continue
        d, pr = r_
        masked = set()
        for k in (e.get("kick_steps") or []):
            masked.update(range(k - 10, k + 10))       # 学習と同じく窓 ±1 チャンク
        n += 1
        for t in range(0, len(st) - 8, 10):
            if t in masked or np.isnan(d[t]) or np.isnan(d[t + 8]): continue
            S += 1
            if 2 <= d[t] <= 7:
                D += 1; dmeds.append(d[t])
                if d[t + 8] <= d[t] - 0.5:
                    C += 1
                    if pr[t + 8] - pr[t] > 0.02: CP += 1
                    elif pr[t + 8] - pr[t] < -0.02: CB += 1
    if n:
        print(f"{name:34s} {n:5d} {C/n:10.2f} {CP/n:12.2f} {CB/n:10.2f} {100*CP/max(C,1):13.0f}%")
