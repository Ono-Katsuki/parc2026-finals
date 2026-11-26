#!/usr/bin/env python3
"""★ 11/09 既存の手本(x は見える量だけ)を今の先生(縁は種類 2 ビット + 推定位置、置く判定のヒステリシス)で付け直す。シムは回さない。
   x の並び(mini4.see): st8(位置は 0, x[6]=指)・r0 3・r1 3・切り詰め 9・見当-手先 6・ZL-手先 z・tanh(lf)・指 2・dw・dz・(箱)。先生は手先基準の差だけで決まるので e=0 で再生、dw/dz は x から戻す。
   usage: relabel.py --data D1,D2 --out D [--check]   (環境変数は手本作りと同じ: PLACE_HYS PLACE_NEAR SENSE_GATE TFIX)"""
import argparse, os, re, sys, glob
from pathlib import Path
import numpy as np
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--check", action="store_true"); ap.add_argument("--bddl", default="work/t3lite/gtr_bddl"); a = ap.parse_args()
HFEAT = int(os.environ.get("HFEAT", 0)); RV2 = int(os.environ.get("RVIS2", 0)); RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}; GATE = float(os.environ.get("SENSE_GATE", .012))
def otype(name): n = (name or "").lower().replace("_", " "); return np.array(["bowl" in n or "plate" in n, "white" in n and "bowl" in n], np.float32)
OBJ = {}
def obj_of(stem):
    if stem not in OBJ:
        p = Path(a.bddl) / f"{stem}.bddl"
        if not p.exists() and len(stem) >= 120: c = sorted(Path(a.bddl).glob(stem + "*.bddl")); p = c[0] if len(c) == 1 else p   # ★ 11/11 mini4 teach は名前を 120 字で切って保存する → 前方一致が 1 本だけならそれ
        t = p.read_text() if p.exists() else ""
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", t, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        OBJ[stem] = gm[0][0] if gm else ""
    return OBJ[stem]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); n = 0; diffs = []
for d in a.data.split(","):
    for p in sorted(Path(d).glob("*.npz")):
        stem = re.sub(r"_\d+$", "", p.stem)
        try: z = np.load(p); x = z["x"]; y0 = z["y"]
        except Exception: continue   # 変換中で書きかけのファイル
        ob = obj_of(stem); fl = otype(ob) if ob else (x[0, 35:37].astype(np.float32) if x.shape[1] >= 37 else np.zeros(2, np.float32))   # ★ プール変換分は種類ビットが x に入っている
        T = M.Teacher(); T.gate = GATE
        if RV2:   # ★ 11/10 夜 RVIS2: 種類 2 ビットの代わりに縁の半径・高さ(名前の定数)。bddl の無いプール変換分は種類ビットから椀の定数へ(マグは中心掴みのまま = 入力 0,0 と整合)
            rv = M.rvis_of(ob) if ob else (RVIS[int(fl[1])] if fl[0] else None); fl = np.array([rv[0] / 0.05, rv[1] / 0.1] if rv else [0.0, 0.0], np.float32)
            if rv: T.rim = ((0.0, 0.0), 0.0); T.rimvis = (float(fl[0]) * 0.05, float(fl[1]) * 0.1)
        elif fl[0]: T.rim = ((0.0, 0.0), 0.0); T.rimvis = RVIS[int(fl[1])]
        Y = []; XN = []; opn = False; off = None
        for t in range(len(x)):
            xt = x[t].astype(np.float64).copy(); w = float(xt[6]); e = np.zeros(3); pl = xt[11:14].copy()
            o0h = np.r_[xt[23:25], xt[29]]
            if HFEAT:   # ★ 11/10 mini4.see と同じ持ち判定・物を手と一緒に動かす・3 ビット(x の並びから復元)
                opn = opn or w > .036; wst = t > 0 and abs(xt[33]) < 0.2; held = (xt[30] > 0 or M.held_by_fingers(w, float(xt[33]) / 1000 if t > 0 else None, opn)) and w > M.HW_LO
                r0 = xt[8:11].copy()
                if not held: off = r0.copy()
                elif xt[30] <= 0 and off is not None: r0 = off.copy()
                r0[2] = max(r0[2], xt[29] + .03) if held else min(r0[2], xt[29] + .01)
                xt[8:11] = r0; xt[14:17] = np.clip(r0 / .03, -1, 1); xt[20:23] = np.clip(r0 / .012, -1, 1)
                XN.append(np.r_[xt[:35], fl, [float(opn), float(wst), float(held)]])
            else: XN.append(np.r_[xt[:35], fl])
            oh = xt[8:11]
            if t > 0: T.wp = w - float(xt[33]) / 1000; T.zp = -float(xt[34]) / 1000
            Y.append(T.act(e, oh, pl, w, o0h))
        Y = np.stack(Y).astype(np.float32); xn = np.stack(XN).astype(np.float32)
        if a.check: diffs.append(float(np.abs(Y - y0).mean()))
        else: np.savez_compressed(out / f"{p.parent.name}_{p.name}", x=xn, y=Y)
        n += 1
        if a.check and n >= 60: break
print("RELABEL_DONE", n, "差", round(float(np.mean(diffs)), 4) if diffs else "-", flush=True)
