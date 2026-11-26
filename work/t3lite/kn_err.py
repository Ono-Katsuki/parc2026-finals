"""★ 11/20 掴み方の網の誤りを c7_ho(全重ね・学習外)の全部の画で 1 枚ずつ数える: 物が画面の内か外か・ノイズの種類・物の名前ごと。usage: kn_err.py <dir> <網.pt> [<網.pt> ...]"""
import sys, glob, json, re, collections, numpy as np, torch
sys.path.insert(0, "kn"); from kind_net import KindNet, label; from yaw_net import Enc, GMU, GSD
dev = "cuda"; d = sys.argv[1]; I, P, T, N, IN, NZ = [], [], [], [], [], []
for f in sorted(glob.glob(f"work/t3lite/{d}/*.npz")):
    z = np.load(f, allow_pickle=True); me = json.loads(str(z["meta"])); n = me.get("obj_name"); w = me.get("world"); w = eval(w) if isinstance(w, str) else w; rc = me.get("pix_rowcol"); rc = eval(rc) if isinstance(rc, str) else rc
    if not n or not w or "obj" not in w: continue
    r = (rc or {}).get("obj"); dp = me.get("pix_depth"); dp = eval(dp) if isinstance(dp, str) else dp; ins = r is not None and 4 <= r[0] < 124 and 4 <= r[1] < 124 and (dp or {}).get("obj", 1) > 0
    m = re.search(r"\|n(\d+)", str(me.get("cond", ""))); nz = int(m.group(1)) if m else int(me.get("noise", 0) or 0)
    I.append(z["image"]); P.append(w["obj"]); T.append(label(n)); N.append(re.sub(r"_\d+$", "", n)); IN.append(ins); NZ.append(("なし", "動きぼけ", "ぼかし", "ズーム", "霧", "すりガラス")[0 if nz == 0 else (nz - 1) // 10 + 1])
I = np.stack(I); P = np.asarray(P, np.float32); T = np.asarray(T, np.float32); IN = np.array(IN); print(d, len(I), "枚 | 物が画面の内", int(IN.sum()), "外・端", int((~IN).sum()), flush=True)
for wp in sys.argv[2:]:
    ck = torch.load(wp, map_location="cpu"); enc = Enc(ck["ref"] if not ck["ref"].startswith("work/t3sub_k") else "work/t3sub_k/model_weights/yaw.pt", dev); m = KindNet(ck["d"]).to(dev); m.load_state_dict(ck["net"]); m.eval()
    with torch.no_grad(): Y = torch.cat([m(enc(I[k:k + 64]).float(), torch.as_tensor((P[k:k + 64] - GMU) / GSD, device=dev).float()).cpu() for k in range(0, len(I), 64)]).numpy()
    E = {"高さ>2cm": np.abs(Y[:, 0] - T[:, 0]) * 10 > 2, "本": (Y[:, 1] > 0) != (T[:, 1] > 0), "モカ": (Y[:, 2] > 0) != (T[:, 2] > 0), "柄": (Y[:, 3] > 0) != (T[:, 3] > 0), "縁": (Y[:, 4] > 0) != (T[:, 4] > 0), "縁の高さ>1cm": (T[:, 4] > 0) & (Y[:, 4] > 0) & (np.abs(Y[:, 6] - T[:, 6]) * 10 > 1), "縁の半径>1cm": (T[:, 4] > 0) & (Y[:, 4] > 0) & (np.abs(Y[:, 5] - T[:, 5]) * 5 > 1)}
    any_ = np.any(np.stack(list(E.values())), 0)
    print("==", wp.split("/")[-1], "| どれか誤り 内 %d/%d 外・端 %d/%d |" % (int((any_ & IN).sum()), int(IN.sum()), int((any_ & ~IN).sum()), int((~IN).sum())), " ".join("%s 内%d/外%d" % (k, int((v & IN).sum()), int((v & ~IN).sum())) for k, v in E.items()), flush=True)
    c1 = collections.Counter(np.array(NZ)[any_ & IN]); c0 = collections.Counter(np.array(NZ)[IN]); print("   ノイズ別(内):", " ".join(f"{k} {c1[k]}/{c0[k]}" for k in c0))
    c1 = collections.Counter(np.array(N)[any_ & IN]); c0 = collections.Counter(np.array(N)[IN]); print("   物別(内):", " ".join(f"{k} {c1[k]}/{c0[k]}" for k in sorted(c0, key=lambda k: -c1[k])[:14]))
