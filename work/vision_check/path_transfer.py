"""10/13 ユーザーの指示。学習データの経路の回り道・姿勢のさまよい・揺れが、
R1 の振る舞いに写るかを基タスク単位の相関で(hesitation_check.py と同じデータ・同じ基タスクの括り)。指標は行動から:
  経路比 = 並進指令の道のり / 開閉で区切った区間ごとの正味の和、回転比 = 回転指令の道のり / 正味、揺れ = 並進の 2 階差の平均。R1 は成功本だけ。"""
import glob, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
exec(open("work/vision_check/hesitation_check.py").read().split("train = collect(")[0].split("def collect(")[0])
def m3(a):
    a = np.asarray(a, np.float64); g = np.sign(a[:, 6]); cut = [0] + list(np.where(np.diff(g) != 0)[0] + 1) + [len(a)]
    P = np.linalg.norm(a[:, :3], axis=1).sum(); N = sum(np.linalg.norm(a[cut[i]:cut[i + 1], :3].sum(0)) for i in range(len(cut) - 1))
    R = np.linalg.norm(a[:, 3:6], axis=1).sum(); RN = sum(np.linalg.norm(a[cut[i]:cut[i + 1], 3:6].sum(0)) for i in range(len(cut) - 1))
    return P / max(N, 1e-6), R / max(RN, 1e-6), float(np.linalg.norm(np.diff(a[:, :3], 2, axis=0), axis=1).mean()), len(a)
def coll(pats, succ_only):
    by = defaultdict(list)
    for pat in pats:
        for f in glob.glob(f"{pat}/*.npz"):
            try:
                z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
            except Exception: continue
            b = base(m.get("task_id", ""))
            if b is None or b in UNS: continue
            for i, e in enumerate(m.get("episodes", [])):
                if succ_only and not e.get("success"): continue
                if f"action_{i}" in z.files: by[b].append(m3(z[f"action_{i}"]))
    return by
T = coll(["work/dpo_data", "work/vision_check/hf_samples/pool_pi05"], True)
R = coll(["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_deep"], True)
rows = [(b, np.median(np.array(T[b]), 0), np.median(np.array(R[b]), 0)) for b in stems if b not in UNS and len(T.get(b, [])) >= 8 and len(R.get(b, [])) >= 20]
print(f"基タスク {len(rows)}")
for j, nm in enumerate(["経路比", "回転比", "揺れ", "step"]):
    x = [r[1][j] for r in rows]; y = [r[2][j] for r in rows]; rho, p = spearmanr(x, y)
    print(f"{nm}: データ 中央 {np.median(x):.2f} → R1 中央 {np.median(y):.2f} | 基タスク間の相関 ρ = {rho:+.2f}(p = {p:.3f})")
# 1 本単位: データの中で経路比の良い半分と悪い半分の差(同じ基タスク内)
d = [np.median([t[0] for t in T[r[0]]]) for r in rows]
# 同じ基タスクの中のばらつき: 良い半分(経路比の下半分)だけ残すと中央値がどれだけ下がるか
for j, nm in enumerate(["経路比", "回転比", "揺れ", "step"]):
    red = []
    for r in rows:
        v = np.array([t[j] for t in T[r[0]]]); red.append(np.median(v[v <= np.median(v)]) / np.median(v) - 1)
    print(f"{nm}: 基タスク内で良い半分だけ残すと中央値 {np.median(red):+.0%}(基タスク間の中央)")
