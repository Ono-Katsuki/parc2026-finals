#!/usr/bin/env python3
"""★ 11/18 cam_net5 の確かめ: camd3(照明の変種)の確かめ課題で、素の画を既定と答えない 70 枚はどの場面か。部屋の正解率を cam_net3 と比べる。 usage: cam_err.py"""
import glob, json, re, sys, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); from cam_net import Net, enc, dec, CL
ST = "work/t3lite/"; rnd = lambda v: np.c_[np.round(v[:, 0]), np.where(v[:, 1] > 7.5, 15, 0), np.round(v[:, 2]), 2 * np.round(v[:, 3] / 2), 2 * np.round(v[:, 4] / 2)]
X, Y, R, T, V = [], [], [], [], []
for f in sorted(glob.glob(ST + "camd3/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+", m["task"])
    for im, v in zip(z["image"], z["view"]): X.append(np.asarray(im, np.uint8)); Y.append(enc(np.asarray(v, np.float32))); R.append(CL.index(c.group(1))); T.append(m["task"]); V.append(np.asarray(v, float))
X = np.stack(X); Y = np.stack(Y); R = np.array(R); pl = np.abs(Y).sum(1) == 0; print("camd3", len(X), "素", int(pl.sum()), "課題", len(set(T)), "素の view の例", V[int(np.where(pl)[0][0])].tolist(), "view の種類(先頭 6)", [list(map(float, u)) for u in np.unique(np.round(np.stack(V), 1), axis=0)[:6]])
import os, time; print("cam_net5.pt", time.strftime("%H:%M", time.localtime(os.path.getmtime(ST + "cam_net5.pt"))))
for nm in ("cam_net3.pt", "cam_net5.pt"):
    ck = torch.load(ST + nm, weights_only=False, map_location="cpu"); m = Net(); m.load_state_dict({k: v.float() for k, v in ck["sd"].items()}); m.eval(); rr, o = [], []
    with torch.no_grad():
        for j in range(0, len(X), 256): a, b = m(torch.tensor(X[j:j + 256]).permute(0, 3, 1, 2).float().div(255)); rr.append(a.argmax(1).numpy()); o.append(b.numpy())
    rr = np.concatenate(rr); pv = dec(np.concatenate(o)); ex = (rnd(pv) == rnd(dec(Y))).all(1); print(f"== {nm}: 部屋 全体 {(rr == R).mean():.3f}", {CL[k]: f"{(rr[R == k] == k).mean():.3f} ({int((R == k).sum())})" for k in range(3)}, f"素で既定 {int(ex[pl].sum())}/{int(pl.sum())}")
    if nm == "cam_net5.pt":
        bad = np.where(pl & ~ex)[0]; sc = collections.Counter(re.search(r"[A-Z_]+SCENE\d+", T[i]).group(0) for i in bad); al = collections.Counter(re.search(r"[A-Z_]+SCENE\d+", T[i]).group(0) for i in np.where(pl)[0]); print("外した素の画 場面別", {k: f"{v}/{al[k]}" for k, v in sc.most_common()})
        d = np.abs(rnd(pv) - rnd(dec(Y)))[bad]; print("外した成分(枚数)", (d > 0).sum(0).tolist(), "予測の中央", np.round(np.median(pv[bad], 0), 2).tolist(), "正解", dec(Y)[bad[0]].tolist()); print("例", [T[i][-70:] for i in bad[:4]])
