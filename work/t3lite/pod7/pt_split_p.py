#!/usr/bin/env python3
"""★ 11/20 通しの最初の点の誤差を Qwen の画素 / 高さ / 視点の網(逆投影の行列)に分ける。
   入力: xl.sh の記録 = xl/<名前>_{0,1}.xlog.ans(Qwen の生の答え・逆投影に使った行列)・xl/<名前>_gt/*.npz(最初の画と本当の画素・本当の位置)・fxh/<名前>_{0,1}.json(結末)。
   画素の正解は評価側が本当のカメラ行列で投影した値(整数に丸め・画面の端へ切り詰め)。
   分け方(水平 cm): 全部 = 逆投影(Qwen の画素, Qwen の高さ, 網の行列) − 本当の位置 / 網 = 逆投影(本当の画素, 本当の高さ, 網の行列) − 本当の位置 / 画素 = 逆投影(Qwen の画素) − 逆投影(本当の画素)(同じ行列・本当の高さ)/ 高さ = Qwen の高さ − 本当の高さ
   usage: pt_split.py <名前(例 xl_u951)> [何か → 1 本ずつ]"""
import sys, json, re, os, numpy as np
S = "work/t3lite/"; A = sys.argv[1]; W = H = 128; rows = []
def px(key, ans):
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans or "")
    if not m: return None
    c_, r_, z_ = [float(m.group(k)) for k in (1, 2, 3)]; return W - 1 - c_ / 1000 * W, r_ / 1000 * H, z_ / 1000
def back(CM, u, v, z):
    Am = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z+CM[1,3]-v*CM[2,3]])
    try: return np.linalg.solve(Am, b)
    except np.linalg.LinAlgError: return np.array([9., 9.])
for k in (0, 1):
    ra = json.load(open(f"{S}pod7/out/{A}_{k}.json")); ra = ra if isinstance(ra, list) else ra.get("rows", ra.get("episodes"))
    an = [a for a in map(json.loads, open(f"{S}pod7/out/{A}_{k}.xlog.ans")) if not a["req"]][-len(ra):]; assert len(an) == len(ra), (len(an), len(ra))
    for a, r in zip(an, ra):
        f = f"{S}pod7/out/{A}_{k}_gt/{r['task'][:120]}_ep{r['ep']}.npz"
        if not os.path.exists(f): print("正解なし", r["task"][:50]); continue
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); CM = np.array(a["cm"]); o = {"task": r["task"], "ep": r["ep"], "ok": bool(r["done"] and not r["collided"]), "cond": r.get("cond", "")}
        for key, wk, src in (("pick", "obj", a["ans0"]), ("place", "tgt", a["ans"])):
            if wk not in m["world"]: continue
            w = np.asarray(m["world"][wk]); vt, ut = m["pix_rowcol"][wk]; q = px(key, src); edge = ut in (0, W - 1) or vt in (0, H - 1)
            cam = float(np.linalg.norm(back(CM, ut, vt, w[2]) - w[:2])) * 100
            if q is None: o[key] = dict(tot=99., cam=cam, pix=99., pxl=99., dz=0., edge=edge); continue
            o[key] = dict(tot=float(np.linalg.norm(back(CM, *q) - w[:2])) * 100, cam=cam, pix=float(np.linalg.norm(back(CM, q[0], q[1], w[2]) - back(CM, ut, vt, w[2]))) * 100, pxl=float(np.hypot(q[0] - ut, q[1] - vt)), dz=(q[2] - w[2]) * 100, edge=edge)
        rows.append(o)
print(f"{A}: {len(rows)} 本・成功 {sum(o['ok'] for o in rows)}")
for key in ("pick", "place"):
    X = [o[key] for o in rows if key in o]; g = lambda n: np.array([x[n] for x in X])
    print(f"  {'掴む点' if key == 'pick' else '置く点'} n {len(X)}(正解が画面の端 {int(g('edge').sum())})| 全部 中央 {np.median(g('tot')):.1f}cm 3cm 超 {(g('tot') > 3).sum()} 6cm 超 {(g('tot') > 6).sum()} 20cm 超 {(g('tot') > 20).sum()} | 画素 中央 {np.median(g('pxl')):.1f}px = {np.median(g('pix')):.1f}cm 3cm 超 {(g('pix') > 3).sum()} 6cm 超 {(g('pix') > 6).sum()} 20cm 超 {(g('pix') > 20).sum()} | 網 中央 {np.median(g('cam')):.1f}cm 3cm 超 {(g('cam') > 3).sum()} 6cm 超 {(g('cam') > 6).sum()} 20cm 超 {(g('cam') > 20).sum()} | 高さ |差| 中央 {np.median(np.abs(g('dz'))):.1f}cm 3cm 超 {(np.abs(g('dz')) > 3).sum()}")
    T = g("tot") > 3; print(f"    3cm 超の {T.sum()} 本の内訳: 画素だけ 3cm 超 {(T & (g('pix') > 3) & (g('cam') <= 3)).sum()}・網だけ {(T & (g('pix') <= 3) & (g('cam') > 3)).sum()}・両方 {(T & (g('pix') > 3) & (g('cam') > 3)).sum()}・どちらも 3cm 以内(高さ・合算) {(T & (g('pix') <= 3) & (g('cam') <= 3)).sum()}")
if len(sys.argv) > 2:
    for o in rows: print(f"  {o['task'][:62]:62s} ep{o['ep']} {int(o['ok'])} " + " ".join(f"{key[:2]} 全 {o[key]['tot']:.1f} 画素 {o[key]['pxl']:.0f}px/{o[key]['pix']:.1f} 網 {o[key]['cam']:.1f} 高 {o[key]['dz']:+.1f}{' 端' if o[key]['edge'] else ''}" for key in ("pick", "place") if key in o) + " " + o["cond"][-28:])
