#!/usr/bin/env python3
"""★ 11/22 通しと同じ入力(snap_patch.py が書き出した 最初の正面の絵 + 本当の Qwen の掴む点の見当)で、ry 網の候補を sim なしで比べる(見るだけ)。
   usage: ry_snap.py <fxh/rq_…(拡張子なし)> <ry.pt,ry.pt,...> [しきい=0]
   出力: 網ごとに「回す」と出た本(課題・本の番号・ロジット・側・yaw・寄せ・見当)と、縁の型の本の数。最初の網は通しのサーバが出した値(o)と突き合わせる(前処理が同じかの確認)。"""
import sys, glob, json, numpy as np, torch
sys.path.insert(0, "work/t3lite"); from yaw_net import Enc, GMU, GSD; import ry_net as R
base = sys.argv[1]; nets = sys.argv[2].split(","); TH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; dev = "mps"
fs = sorted(glob.glob(base + ".dbg.jsonl.snap/*.npz")); J = json.load(open(base + ".json")); J = J if isinstance(J, list) else J.get("rows", J.get("episodes", J))
Z = [np.load(f, allow_pickle=True) for f in fs]; Z = [z for z in Z if int(z["nrq"]) == 0]   # 聞き直しの分は除く
if len(Z) != len(J): print(f"★ 本の数が合わない: 書き出し {len(Z)} / 結果 {len(J)} → 指示文で順に対応させる")
I = np.stack([z["img"] for z in Z]); P = np.stack([z["pk"][:3] for z in Z]).astype(np.float32); rim = np.array([float(z["kd"][4]) > 0 for z in Z]); O = np.stack([z["o"] for z in Z])
nm = [(J[i]["task"], J[i]["ep"]) if len(Z) == len(J) else (str(Z[i]["ins"]), -1) for i in range(len(Z))]
print(base.split("/")[-1], len(Z), "本・縁の型", int(rim.sum()))
for k, w in enumerate(nets):
    W = torch.load(w, weights_only=False, map_location="cpu"); enc = Enc(W["ref"], dev); m = R.RyNet(W["d"]).to(dev).eval(); m.load_state_dict(W["net"])
    with torch.no_grad():
        F = torch.cat([enc(I[i:i + 32]).cpu() for i in range(0, len(I), 32)]); g = torch.as_tensor((P - GMU) / GSD)
        y = torch.cat([m(F[i:i + 256].float().to(dev), g[i:i + 256].to(dev)).cpu() for i in range(0, len(F), 256)]).numpy()
    on = (y[:, 0] > TH) & rim
    print(f"== {w.split('/')[-1]}: 回す {int(on.sum())} 本(縁の型 {int(rim.sum())} 本のうち)" + (f" | サーバの値との差の最大(ロジット) {np.abs(y[:, 0] - O[:, 0])[rim].max():.3f}" if k == 0 and rim.any() else ""))
    for i in np.where(rim)[0]:
        if on[i] or ("drawer" in nm[i][0] and "bowl" in nm[i][0]) or y[i, 0] > -3:
            print("  %s %-62s #%d | 回す %+6.1f 側 %+5.1f yaw %5.1f 寄せ %.1fcm | 見当 [%+.3f %+.3f %.3f]" % ("●" if on[i] else "・", nm[i][0][:62], nm[i][1], y[i, 0], y[i, 1], 90 * y[i, 2], 10 * y[i, 3], P[i][0], P[i][1], P[i][2]))
