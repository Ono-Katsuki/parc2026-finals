import sys, os, numpy as np, torch, glob, re
os.environ.update(BOW_TYPE="1", HFEAT="1")
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M, mini3 as X; sys.argv = _av
hd = X.Head("work/t3lite/mini20/head_h0.pt")
st = {}
for d in ["rl", "rlu", "rlp"]:
    fs = sorted(glob.glob(f"work/t3lite/mini20/{d}/*.npz")); np.random.default_rng(0).shuffle(fs)
    for p in fs[:1500]:
        z = np.load(p); x, y = z["x"], z["y"]; g = y[:, 6] > 0
        if not g.any(): k = (d, tuple(x[0, 35:37].astype(int)), "閉じない"); st.setdefault(k, []).append(0); continue
        t0 = int(np.argmax(g)); k = (d, tuple(x[0, 35:37].astype(int)))
        with torch.no_grad(): pr = np.stack([hd(x[t]) for t in range(max(0, t0 - 3), min(len(x), t0 + 8))])
        on = pr[min(3, t0):, 6]; # 先生が閉じ始めてからの頭の指
        st.setdefault(k, []).append((float(on[0] > 0), float((on[:3] > 0).mean()), float((on > 0).mean()), float(np.linalg.norm(x[t0, 8:10])), float(x[t0, 10]), len(x)))
for k, v in sorted(st.items(), key=str):
    if k[-1] == "閉じない": print(k, len(v)); continue
    a = np.array(v); print(k, "試行", len(a), "閉じ始めの 1 コマ目で頭も閉じる", round(a[:, 0].mean(), 3), "3 コマ", round(a[:, 1].mean(), 3), "8 コマ", round(a[:, 2].mean(), 3), "閉じる時の水平距離 中央", round(np.median(a[:, 3]) * 100, 1), "cm 高さ差", round(np.median(a[:, 4]) * 100, 1))
