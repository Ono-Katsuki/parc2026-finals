#!/usr/bin/env python3
"""★ 11/09 プールの T3 向きの手本(約 2,100 本、OFT・手続き採取)を頭の学習データへ(ユーザーの指示)。
   全コマの正面・手首を補正器 dref4 にまとめて通し、mini4.see と同じ x(37: 種類 2 ビット)を作る。見当は掴む/置く手先 − 2cm/8cm + noisy_prior と同じずれ。
   答えは relabel.py と同じく今の先生を e=0 で再生。u40 の評価 init と最初の画面が同じ手本は外す(gt_t3d と同じ判定)。
   usage: pool_head.py --out D [--shard k/n] [--limit N]   (環境変数: SENSE_CLIP SENSE_GATE DREF_CLIP PLACE_HYS PLACE_NEAR TFIX)"""
import argparse, json, os, re, sys, glob, random, time
from pathlib import Path
import numpy as np, torch
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); sys.path.insert(0, "oft_gpu"); import mini3 as X; M = X.M; sys.argv = _av
from t3lite import _frames
import refine_train as RT
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ref", default="work/t3lite/refd/dref4.pt"); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--others", type=int, default=0); ap.add_argument("--fwd", type=int, default=0); ap.add_argument("--per", type=int, default=0); ap.add_argument("--skip", type=int, default=0, help="★ 11/10 続きから: 対象の並びの先頭 N 本を飛ばす(並びは pool_index の順で決定的)"); a = ap.parse_args()
DEV = X.DEV; CLIP = float(os.environ.get("SENSE_CLIP", .1)); GATE = float(os.environ.get("SENSE_GATE", .012)); DC = float(os.environ.get("DREF_CLIP", 0))
RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}
def otype(n): n = (n or "").lower(); return np.array(["bowl" in n or "plate" in n, "white" in n and "bowl" in n], np.float32)
def name(ins):
    m = re.search(r"\b(?:put|pick up|take|place|move|grab|stack|pick|remove|lift) (?:both )?(?:the )?(.+?) (?:on|in|into|to|off|out|at|and|from|behind|onto|inside|under|next|back)\b", ins); return m.group(1) if m else ""
EV = [np.asarray(Image.fromarray(np.ascontiguousarray(np.load(f, allow_pickle=True)["image"])).resize((32, 32)), float) for f in glob.glob("work/t3lite/gt_u40/*.npz")]
sn = X.Sense(a.ref); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = [json.loads(l) for l in open("work/t3lite/pool_index.jsonl")]
T3D = lambda r: r["ins"].split()[:1] in (["take"], ["remove"], ["lift"]) or "/pool_t3" in r["file"] or "t3oft" in r["file"]
R = [r for r in R if "err" not in r and r.get("pick") and r.get("place") and ((not T3D(r)) if a.fwd else (T3D(r) and (bool(r.get("u55")) != bool(a.others))))]   # ★ --fwd 1: 順方向(T3 でない)拾う・置く手本   # ★ --others 1: u55 以外の T3 向き(18,328 本)
if a.per:   # 課題 × 指示文ごとに a.per 本まで
    import collections; g_ = collections.defaultdict(list); rr_ = random.Random(0)
    for r in R: g_[(re.sub(r"(_\d+)?(__i\d+)?\.npz$", "", os.path.basename(r["file"]))[:90], r["ins"])].append(r)
    R = []
    for v in g_.values(): rr_.shuffle(v); R += v[:a.per]
    rr_.shuffle(R); print("課題×指示文", len(g_), "選んだ", len(R), flush=True)
k_, n_ = map(int, a.shard.split("/")); R = R[k_::n_]
R = R[a.skip:]
if a.limit: R = R[:a.limit]
rng = np.random.default_rng(100 + k_); nok = nsame = 0; t0 = time.time(); nfr = 0
def sense_batch(F, W, ST, prior):
    st = ST.astype(np.float32); cnd = RT.cond(st, np.repeat(prior[None], len(st), 0)); c = (torch.as_tensor(cnd, device=DEV) - sn.mu) / sn.sd
    f = torch.as_tensor(F, device=DEV).permute(0, 3, 1, 2).float() / 255; w = torch.as_tensor(W, device=DEV).permute(0, 3, 1, 2).float() / 255; B = len(f)
    with torch.no_grad():
        x = torch.cat([f, w]); x = (torch.nn.functional.interpolate(x, size=(sn.G * 14, sn.G * 14), mode="bilinear", align_corners=False) - sn.MEAN) / sn.STD
        h = (sn.d(pixel_values=x).last_hidden_state[:, 1:] - sn.pmu) @ sn.P.T; h = h.reshape(2 * B, sn.G, sn.G, -1).permute(0, 3, 1, 2) / sn.sc
        y = sn.m(h[:B], h[B:], c).cpu().numpy()
    if sn.res: y[:, :6] += cnd[:, 8:14]
    if DC:
        m_ = y[:, 6] <= 0; c0 = cnd[:, 8:11]; y[m_, :3] = c0[m_] + np.clip(y[m_, :3] - c0[m_], -DC * 10, DC * 10)
    return y[:, :3] / 10, y[:, 3:6] / 10, y[:, 6]
for r in R:
    try:
        z = np.load(r["file"], allow_pickle=True); k = r["ep"]; S9 = np.asarray(z[f"state_{k}"], np.float64); T = len(S9)
        Fd = _frames(z[f"front_{k}"], range(T)); Wd = _frames(z[f"wrist_{k}"], range(T))
        if len(Fd) < T or len(Wd) < T: continue
        F = np.stack([Fd[i] for i in range(T)]); W = np.stack([Wd[i] for i in range(T)])
        if F.shape[1] != 128: continue
        sm = np.asarray(Image.fromarray(F[0]).resize((32, 32)), float)
        if any(np.abs(sm - g_).mean() < 8 for g_ in EV): nsame += 1; continue
        if S9[0, 7] < .012: continue
        o0 = np.array(r["pick"]) - [0, 0, .02]; tg = np.array(r["place"]) - [0, 0, .08]; sig = [.02, .04, .08][rng.integers(3)]
        prior = np.r_[o0 + rng.normal(0, sig, 3) * [1, 1, .5], tg + rng.normal(0, 1.5 * sig, 3) * [1, 1, .5]]
        ST = np.stack([X.M.rawstate({"robot0_eef_pos": s[:3], "robot0_eef_quat": s[3:7], "robot0_gripper_qpos": s[7:9]}) for s in S9])
        R0, R1, LF = [], [], []
        for i in range(0, T, a.bs):
            r0, r1, lf = sense_batch(F[i:i + a.bs], W[i:i + a.bs], ST[i:i + a.bs], prior); R0.append(r0); R1.append(r1); LF.append(lf)
        R0 = np.concatenate(R0); R1 = np.concatenate(R1); LF = np.concatenate(LF)
        fl = otype(name(r["ins"])); Tc = M.Teacher(); Tc.gate = GATE
        if fl[0]: Tc.rim = ((0.0, 0.0), 0.0); Tc.rimvis = RVIS[int(fl[1])]
        ZL = None; wp = None; zp = None; XS = []; YS = []
        for t in range(T):
            e = S9[t, :3]; w = float(S9[t, 7]); held = LF[t] > 0 and w > .004; oh = e + R0[t]; r1 = R1[t]
            if CLIP and not held: oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -CLIP, CLIP)
            if ZL is None or (not held and w > .03): ZL = float(oh[2])
            oh[2] = max(oh[2], ZL + .03) if held else min(oh[2], ZL + .01); r0 = oh - e
            dw = 0.0 if wp is None else w - wp; dz = 1.0 if zp is None else e[2] - zp; wp = w; zp = float(e[2])
            st = ST[t].astype(np.float32).copy(); st[:3] = 0
            x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e, [ZL - e[2], np.tanh(LF[t]), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], fl]).astype(np.float32)
            XS.append(x); YS.append(Tc.act(e, oh, e + r1, w, np.r_[prior[:2], ZL]))
        np.savez_compressed(out / f"{abs(hash(r['file'])) % 10**12}_{k}.npz", x=np.stack(XS), y=np.stack(YS).astype(np.float32)); nok += 1; nfr += T
        if nok % 20 == 0 and DEV == "mps": torch.mps.empty_cache()   # ★ 11/10 16 時間で 8.4GB まで膨らみスワップで空回りした
        if nok % 20 == 0: print(f"  {nok} 本 {nfr} コマ 同じ画面 {nsame} {nfr / (time.time() - t0):.1f} コマ/秒", flush=True)
    except Exception as e: print("ERR", type(e).__name__, str(e)[:80], flush=True)
print("POOL_HEAD_DONE", nok, nfr, "同じ画面", nsame, flush=True)
