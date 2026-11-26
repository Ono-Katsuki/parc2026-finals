"""10/04 ユーザーの指示。出どころごとに成功エピソードを 4 本、
学習と同じ前処理(JPEG → 180°回転 → 224 → 中央 0.9 切り抜き)を通した画像を並べ、数(大きさ・暗さ・長さ)も出す。"""
import glob, io, json, math, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "oft")
import convert_data as cd
HF = "work/vision_check/hf_samples"
GROUPS = {
    "A_R1": [("R1 dpo_data", "work/dpo_data"), ("R1+R2 pool_pi05", f"{HF}/pool_pi05")],
    "B_self": [("R2 pool_mac_t12(R1自身)", "work/pool_mac_t12"), ("R2 pool_mac_t12_pi(π自身)", "work/pool_mac_t12_pi"), ("R2 pool_oft(旧OFT)", f"{HF}/pool_oft")],
    "C_human": [("R2 pool_hrep_lp(人手再生)", "work/pool_hrep_lp"), ("R2 pool_l90_replay", "work/pool_l90_replay"), ("R2 pool_hrep_ol", "work/pool_hrep_ol")],
    "D_proc": [("R2 pool_hrep_ris(寄せ+再生)", "work/pool_hrep_ris"), ("R2 pool_shift_lp(物ずらし)", "work/pool_shift_lp"), ("R2 pool_l90_ris", "work/pool_l90_ris")],
    "E_rp": [("R2 pool_t2boost", f"{HF}/pool_t2boost"), ("R2 pool_self_oft", f"{HF}/pool_rp/pool_self_oft"), ("R2 pool_kick_ris", f"{HF}/pool_rp/pool_kick_ris")],
    "F_rp2": [("R2 pool_rp_oft_objects", f"{HF}/pool_rp/pool_rp_oft_objects"), ("R2 pool_rp_pi_objects", f"{HF}/pool_rp/pool_rp_pi_objects"), ("R2 pool_rp_oft_camera", f"{HF}/pool_rp/pool_rp_oft_camera")],
    "G_fast": [("R2 pool_fast_t12", f"{HF}/pool_fast_t12"), ("R2 pool_fast_struct", f"{HF}/pool_fast_struct"), ("R2 pool_lang_swap", "work/pool_lang_swap")],
}
def prep(jpg):   # 学習と同じ(train_oft_sft._img)
    a = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), np.uint8)[::-1, ::-1]
    im = Image.fromarray(a).resize((224, 224), Image.LANCZOS) if a.shape[0] != 224 else Image.fromarray(a)
    f = math.sqrt(0.9); s = int(224 * f); o = (224 - s) // 2
    return im.crop((o, o, o + s, o + s)).resize((224, 224), Image.LANCZOS)
rng = random.Random(0); T = 112; stats = {}
for gname, srcs in GROUPS.items():
    rows = []
    for label, d in srcs:
        fs = sorted(glob.glob(f"{d}/*.npz")); rng.shuffle(fs)
        st = {"files": len(fs), "eps": 0, "dark": 0, "frames": 0, "size": set(), "len": []}
        got = 0
        for f in fs:
            if got >= 4: break
            try:
                z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
            except Exception as e:
                continue
            eps = m.get("episodes", [])
            idx = [i for i, e in enumerate(eps) if e.get("success") and f"front_{i}" in z.files]
            if not idx: continue
            i = rng.choice(idx)
            fr, wr = cd.jpeg_list(z[f"front_{i}"]), cd.jpeg_list(z[f"wrist_{i}"])
            if len(fr) < 3 or len(wr) < 3: continue
            n = len(fr); st["eps"] += 1; st["len"].append(n)
            sz = Image.open(io.BytesIO(fr[0])).size; st["size"].add(sz)
            for j in range(0, n, max(1, n // 10)):
                st["frames"] += 1
                if np.asarray(Image.open(io.BytesIO(fr[j])).convert("L"), np.float32).mean() < 8: st["dark"] += 1
            ts = [0, int(n * 0.45), int(n * 0.85)]
            ims = [prep(fr[t]) for t in ts] + [prep(wr[int(n * 0.45)]), prep(wr[int(n * 0.85)])]
            cat = m.get("category", "?"); tid = m.get("task_id", Path(f).stem)
            rows.append((f"{label} | {cat[:12]} | {tid[:58]} | {n}step", ims)); got += 1
        stats[label] = {k: (sorted(v) if isinstance(v, set) else (int(np.median(v)) if k == "len" and v else v)) for k, v in st.items()}
    W = 5 * (T + 2); H = len(rows) * (T + 14)
    cv = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(cv)
    for r, (lab, ims) in enumerate(rows):
        y = r * (T + 14)
        dr.text((2, y), lab.encode("ascii", "replace").decode() if False else lab, fill="red")
        for c, im in enumerate(ims):
            cv.paste(im.resize((T, T), Image.LANCZOS), (c * (T + 2), y + 12))
    cv.save(f"work/vision_check/sheet_{gname}.png")
for k, v in stats.items(): print(k, v)
