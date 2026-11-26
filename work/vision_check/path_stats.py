"""10/04 ユーザーの指示。出どころごとに成功エピソードの経路の性質を数える。"""
import glob, json, random, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "oft_gpu")
from make_mix import approach_mode, approach_straightness
HF = "work/vision_check/hf_samples"
SRC = [("R1 pool_pi05(π)", f"{HF}/pool_pi05", 999), ("R1 dpo_data(π)", "work/dpo_data", 999),
       ("R2 R1自身 mac_t12", "work/pool_mac_t12", 300), ("R2 R1自身 mac_t12_rb", "work/pool_mac_t12_rb", 300),
       ("R2 π自身 mac_t12_pi", "work/pool_mac_t12_pi", 300), ("R2 人手再生 hrep_lp", "work/pool_hrep_lp", 300),
       ("R2 人手 配置 hrep_ol", "work/pool_hrep_ol", 200), ("R2 寄せ+再生 hrep_ris", "work/pool_hrep_ris", 200),
       ("R2 物ずらし shift_lp", "work/pool_shift_lp", 99), ("R2 言葉 lang_swap", "work/pool_lang_swap", 300),
       ("R2 L90 人手再生", "work/pool_l90_replay", 300), ("R2 旧OFT pool_oft", f"{HF}/pool_oft", 99),
       ("R2 Runpod rp_*/kick/self", f"{HF}/pool_rp", 99), ("R2 fast_t12/struct", f"{HF}/pool_fast_*", 99), ("R2 t2boost", f"{HF}/pool_t2boost", 99)]
stems = sorted(p.split("/")[-1][:-4] for p in glob.glob("work/pool_human_lp40/*.npz"))
def base(tid):
    c = [s for s in stems if tid == s or tid.startswith(s + "_")]
    return max(c, key=len) if c else None
def ep_feats(a, st):
    a = np.asarray(a, np.float64); st = np.asarray(st, np.float64); g = a[:, 6]
    closes = int(((g[1:] > 0) & (g[:-1] <= 0)).sum() + (g[0] > 0))
    pos = np.nonzero(g > 0)[0]; tc = int(pos[0]) if len(pos) else None
    f = {"steps": len(a), "closes": closes, "mode": approach_mode(a), "straight": approach_straightness(a)}
    if tc is not None and tc > 5 and st.ndim == 2 and len(st) >= len(a):
        p = st[:, :3]; v = np.linalg.norm(np.diff(p[:tc], axis=0), axis=1)
        f["stall"] = int((v < 0.001).sum())            # 掴む前に止まっていた step 数
        # 掴んでから横に 3cm 動くまでに上げた高さ
        after = p[tc:]; d = np.linalg.norm(after[:, :2] - after[0, :2], axis=1); k = np.nonzero(d > 0.03)[0]
        if len(k): f["lift_before_move"] = float(after[:k[0] + 1, 2].max() - after[0, 2])
    return f
rng = random.Random(0); rows = {}
for lab, pat, nmax in SRC:
    fs = sorted(glob.glob(f"{pat}/**/*.npz", recursive=True) if "pool_rp" in pat else glob.glob(f"{pat}/*.npz")); rng.shuffle(fs)
    R = []
    for f in fs[:nmax]:
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
        except Exception: continue
        b = base(m.get("task_id", "")) or m.get("base_task") or m.get("task_id", "")[:60]
        for i, e in enumerate(m.get("episodes", [])):
            if not e.get("success") or f"action_{i}" not in z.files: continue
            st = z[f"state_{i}"] if f"state_{i}" in z.files else np.zeros((0, 9))
            R.append({"base": b, **ep_feats(z[f"action_{i}"], st)})
    rows[lab] = R
def multimodal(R):
    by = defaultdict(list)
    for r in R:
        if r["mode"] is not None: by[r["base"]].append(r["mode"])
    n = mm = 0; minority = tot = 0
    for b, L in by.items():
        if len(L) < 6: continue
        c = Counter(x for x in L if x != "V")
        if not c: continue
        n += 1; top = c.most_common(1)[0][1]; s = sum(c.values())
        mm += int(len(c) >= 2 and (s - top) / s >= 0.2); minority += s - top; tot += s
    return n, mm, (minority / tot if tot else float("nan"))
print(f"{'出どころ':24s} {'本数':>5s} {'長さ':>5s} {'掴み直し':>8s} {'まっすぐ':>8s} {'曲がり<0.7':>9s} {'止まり':>6s} {'上げてから横':>10s} {'2山の基タスク':>12s} {'少数派の向き':>10s}")
for lab, R in rows.items():
    if not R: print(lab, "なし"); continue
    st = [r["straight"] for r in R if r["straight"] is not None]
    lb = [r["lift_before_move"] for r in R if "lift_before_move" in r]
    sl = [r["stall"] for r in R if "stall" in r]
    n, mm, mino = multimodal(R)
    print(f"{lab:24s} {len(R):5d} {np.median([r['steps'] for r in R]):5.0f} {100*np.mean([r['closes']>=2 for r in R]):7.0f}% {np.median(st) if st else float('nan'):8.2f} {100*np.mean([s<0.7 for s in st]) if st else float('nan'):8.0f}% {np.median(sl) if sl else float('nan'):6.0f} {np.median(lb)*100 if lb else float('nan'):8.1f}cm {mm:4d}/{n:<4d}     {100*mino:6.0f}%")
json.dump({k: v for k, v in rows.items()}, open("work/vision_check/path_stats.json", "w"), ensure_ascii=False)
