#!/usr/bin/env python3
"""★ 11/21 付け直したラベルへ頭がどれだけ動いたかを、シムなしで測る(測定専用)。
   元の束と付け直した束(relabel2.py の出力。変わった本だけ実ファイル)から、ラベルが変わったコマを集め、頭ごとに
   |頭 − 元のラベル|・|頭 − 新しいラベル|(並進 3 つと指の平均)と、変わらないコマでの |頭 − ラベル| を出す。
   usage: lab_shift.py <付け直しの置き場> <元の束,元の束,...> <1 束あたりの本数> 名前=head.pt ...   印 LAB_SHIFT_DONE"""
import sys
from pathlib import Path
import numpy as np, torch
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M; sys.argv = _av
out, srcs, n = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]); heads = [h.split("=") for h in sys.argv[4:]]
rng = np.random.default_rng(0); Xc, Yo, Yn, Xu, Yu = [], [], [], [], []
for d in srcs:
    fs = [p for p in sorted((out / Path(d).name).glob("*.npz")) if not p.is_symlink()]
    for p in [fs[i] for i in sorted(rng.choice(len(fs), min(n, len(fs)), replace=False))]:
        z0 = np.load(Path(d) / p.name); z1 = np.load(p); x = z0["x"].astype(np.float32); y0 = z0["y"].astype(np.float32); y1 = z1["y"].astype(np.float32)
        assert np.array_equal(z0["x"], z1["x"]), p
        ch = np.abs(y1 - y0).max(1) > 1e-6; Xc.append(x[ch]); Yo.append(y0[ch]); Yn.append(y1[ch]); Xu.append(x[~ch]); Yu.append(y0[~ch])
Xc, Yo, Yn, Xu, Yu = (np.concatenate(v) for v in (Xc, Yo, Yn, Xu, Yu)); I = [0, 1, 2, 6]
print(f"変わったコマ {len(Xc)}・変わらないコマ {len(Xu)}・新旧のラベルの差 {np.abs(Yn - Yo)[:, I].mean():.4f}")
for name, hp in heads:
    K = torch.load(hp, weights_only=False, map_location="cpu"); D = int(K["d_in"]); net = M.make_head(D, K["hidden"]); net.load_state_dict(K["net"]); net.eval()
    def f(x):
        if x.shape[1] < D: x = np.concatenate([x, np.zeros((len(x), D - x.shape[1]), np.float32)], 1)
        with torch.no_grad(): return net((torch.as_tensor(x) - torch.as_tensor(K["mu"])) / torch.as_tensor(K["sd"])).numpy()
    pc = f(Xc); pu = f(Xu); eo = np.abs(pc - Yo)[:, I].mean(); en = np.abs(pc - Yn)[:, I].mean()
    print(f"{name}: 変わったコマ |頭 − 元| {eo:.4f} |頭 − 新| {en:.4f}(各軸 x {np.abs(pc - Yn)[:, 0].mean():.4f} y {np.abs(pc - Yn)[:, 1].mean():.4f} z {np.abs(pc - Yn)[:, 2].mean():.4f} 指 {np.abs(pc - Yn)[:, 6].mean():.4f})・変わらないコマ |頭 − ラベル| {np.abs(pu - Yu)[:, I].mean():.4f}", flush=True)
print("LAB_SHIFT_DONE")
