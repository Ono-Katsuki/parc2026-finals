"""正常軌道の多様体からの「ずれ」を、RIS 開始 / kick 復帰 / 失敗直前 / 正常 で比べる(2026-09-26、ユーザーの指示)。
多様体 = 同じ基タスクの成功エピソード(RIS・kick 無し、視覚系 4 カテゴリ、偶数番)の手先位置の点群(グリッパ開閉で層別)。
距離 = 最近傍までの距離(cm)。"""
import json, sys, re, glob, os
from collections import defaultdict
import numpy as np
from pathlib import Path
sys.path.insert(0, "oft_gpu"); from rp_pick_tasks import base_of
fold = lambda b: re.sub(r"_moved$", "", b)
VIS = {"Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints"}
KICK = sys.argv[1]
def load(pools):
    for p in pools:
        for f in glob.glob(p + "/*.npz"):
            try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
            except Exception: continue
            for e in m["episodes"]:
                i = e.get("ep", 0)
                if f"state_{i}" not in z.files: continue
                st = np.asarray(z[f"state_{i}"], np.float32)
                if st.ndim != 2 or st.shape[1] < 9 or len(st) < 6: continue
                yield m, e, st
def phase(st): return (np.abs(st[:, 7] - st[:, 8]) > 0.03).astype(int)  # 1=開
import zlib
mani = defaultdict(lambda: {0: [], 1: []}); q = defaultdict(list)
pops = defaultdict(list)  # name -> list of (base, pts, phases)
for m, e, st in load(["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_pi", "work/pool_mac_t12_pi_rb"]):
    b = fold(base_of(m["task_id"])); c = m["category"]; ok = e.get("success") and not e.get("collided")
    ris = float(e.get("ris", 0) or 0); kicked = bool(e.get("kick_steps"))
    if kicked: continue
    ph = phase(st); ee = st[:, :3]
    if c in VIS and ris == 0:
        side = zlib.crc32(m["task_id"].encode()) % 2
        if ok and side == 0:
            for p in (0, 1): mani[b][p].append(ee[ph == p])
            continue
        if ok: pops["正常(成功・途中)"].append((b, ee[10::3], ph[10::3])); pops["正常(開始 t0-5)"].append((b, ee[:6], ph[:6]))
        else:
            n = 10 if e.get("collided") else 30
            pops["失敗直前(衝突 10 / 時間切れ 30 step)"].append((b, ee[-n:], ph[-n:]))
    elif c == "Robot Initial States":
        pops["RIS 開始 t0-5"].append((b, ee[:6], ph[:6]))
        if ok: pops["RIS 成功・途中(t≥20)"].append((b, ee[20::3], ph[20::3]))
        else:
            n = 10 if e.get("collided") else 30
            pops["RIS 失敗直前"].append((b, ee[-n:], ph[-n:]))
for m, e, st in load(sorted(glob.glob(KICK + "/pool_kick_*"))):
    b = fold(base_of(m["task_id"])); ks = e.get("kick_steps") or []
    if not ks: continue
    ph = phase(st); ee = st[:, :3]
    # 蹴り窓の直後 15 step(窓は連続区間の集合)
    ks = sorted(int(x) for x in ks); ends = [ks[i] for i in range(len(ks)) if i == len(ks) - 1 or ks[i + 1] != ks[i] + 1]
    idx = [t for en in ends for t in range(en + 1, min(en + 16, len(ee)))]
    if idx: pops["kick 復帰(窓の直後 15 step)"].append((b, ee[idx], ph[idx]))
    pops["kick 開始 t0-5(RIS 併用)"].append((b, ee[:6], ph[:6]))
try:
    from scipy.spatial import cKDTree as KD
except Exception:
    KD = None
trees = {}
for b, d in mani.items():
    for p in (0, 1):
        pts = np.concatenate(d[p]) if d[p] else np.zeros((0, 3), np.float32)
        if len(pts) > 40000: pts = pts[np.random.default_rng(0).choice(len(pts), 40000, replace=False)]
        trees[(b, p)] = None if len(pts) == 0 else (KD(pts) if KD else pts)
def dist(b, pts, ph):
    out = []
    for p in (0, 1):
        sel = pts[ph == p]
        if not len(sel): continue
        t = trees.get((b, p))
        if t is None: continue
        d = t.query(sel)[0] if KD else np.sqrt(((sel[:, None, :] - t[None]) ** 2).sum(-1)).min(1)
        out.append(d)
    return np.concatenate(out) * 100 if out else np.zeros(0)
print(f"多様体: 基タスク {len(mani)} 種、点群合計 {sum(sum(len(x) for x in d[p]) for d in mani.values() for p in (0,1)):,}")
print(f"{'集団':34s}{'ep':>6s}{'点':>8s}{'中央':>7s}{'p75':>7s}{'p90':>7s}{'>3cm':>7s}{'>5cm':>7s}  (cm)")
for name in ["正常(開始 t0-5)", "正常(成功・途中)", "RIS 開始 t0-5", "RIS 成功・途中(t≥20)", "失敗直前(衝突 10 / 時間切れ 30 step)", "RIS 失敗直前", "kick 開始 t0-5(RIS 併用)", "kick 復帰(窓の直後 15 step)"]:
    ds = [dist(b, pts, ph) for b, pts, ph in pops.get(name, []) if b in mani]
    ds = [d for d in ds if len(d)]
    if not ds: print(f"{name:34s}  (無し)"); continue
    a = np.concatenate(ds)
    print(f"{name:34s}{len(ds):6d}{len(a):8d}{np.median(a):7.2f}{np.percentile(a,75):7.2f}{np.percentile(a,90):7.2f}{np.mean(a>3):7.1%}{np.mean(a>5):7.1%}")
