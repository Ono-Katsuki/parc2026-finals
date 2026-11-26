#!/usr/bin/env python3
"""★ 11/18 camd3 の部屋違いは真っ黒な画か(Mac は照明の変種の一部を真っ黒に描く)。明るさ別に cam_net5 の部屋の正解率を出す。 usage: cam_err2.py"""
import glob, json, re, sys, numpy as np, torch
sys.path.insert(0, "work/t3lite"); from cam_net import Net, CL
ST = "work/t3lite/"; ck = torch.load(ST + "cam_net5.pt", weights_only=False, map_location="cpu"); m = Net(); m.load_state_dict({k: v.float() for k, v in ck["sd"].items()}); m.eval()
for d in ("camd3", "camd2"):
    X, R = [], []
    for f in sorted(glob.glob(ST + d + "/*.npz"))[::(1 if d == "camd3" else 4)]:
        z = np.load(f, allow_pickle=True); c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE", json.loads(str(z["meta"]))["task"])
        for im in z["image"]: X.append(np.asarray(im, np.uint8)); R.append(CL.index(c.group(1)))
    X = np.stack(X); R = np.array(R); br = X.reshape(len(X), -1).mean(1); rr = []
    with torch.no_grad():
        for j in range(0, len(X), 256): rr.append(m(torch.tensor(X[j:j + 256]).permute(0, 3, 1, 2).float().div(255))[0].argmax(1).numpy())
    ok = np.concatenate(rr) == R; print(f"== {d} {len(X)} 枚 明るさの平均 5 未満(真っ黒) {(br < 5).mean():.3f}")
    for k in range(3):
        s = R == k; print(f"  {CL[k]}: 真っ黒 {(br[s] < 5).mean():.3f} | 部屋の正解 真っ黒 {ok[s & (br < 5)].mean() if (s & (br < 5)).any() else float('nan'):.3f} / 暗め(5〜40) {ok[s & (br >= 5) & (br < 40)].mean() if (s & (br >= 5) & (br < 40)).any() else float('nan'):.3f} ({int((s & (br >= 5) & (br < 40)).sum())}) / 普通 {ok[s & (br >= 40)].mean():.3f} ({int((s & (br >= 40)).sum())})")
