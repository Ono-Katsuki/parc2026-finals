#!/usr/bin/env python3
"""★ 11/20 サーバへ入れた切り出し版(_yc)が学習の台本(yaw_crop.py)と同じ答えを出すかの照合。
   usage: yc_test.py <書き換え後のサーバの dir> <cam_gen7 の dir> <key: book|mk|fp> <名前の正規表現>   本当の位置・本当のカメラ行列を渡して、向きの誤差(と中心)を数える(yaw_crop.py の「見当 0cm ずれ」の行と合うはず)"""
import sys, os, glob, json, re, types, importlib.util, numpy as np, torch
d, src, key, rx = sys.argv[1:5]
sp = importlib.util.spec_from_file_location("ps", f"{d}/policy_server.py"); ps = importlib.util.module_from_spec(sp); sp.loader.exec_module(ps)
from transformers import AutoModel
dev = "cuda" if torch.cuda.is_available() else "cpu"; D = f"{d}/model_weights"
me_ = types.SimpleNamespace(torch=torch, dev=dev, dino=AutoModel.from_pretrained(f"{D}/dinov2").to(dev).eval(), MEAN=torch.tensor([.485, .456, .406], device=dev)[None, :, None, None], STD=torch.tensor([.229, .224, .225], device=dev)[None, :, None, None], yc={}, CM=None)
c_ = torch.load(f"{D}/yc_{key}.pt", weights_only=False, map_location="cpu"); n_ = ps._YCHead(no=4 if c_["ctr"] else 2).to(dev).eval(); n_.load_state_dict(c_["net"]); me_.yc[key] = (n_, 1 if c_["full"] else 2, float(c_["half"]), int(c_["res"]), float(c_.get("cs", 1.0))); K = me_.yc[key][1]
E, C, none = [], [], 0
for p in sorted(glob.glob(f"{src}/*.npz")):
    z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"])); n = m.get("obj_name") or ""
    if not re.search(rx, n) or m.get("yaw") is None or "obj" not in m["world"]: continue
    rc = m["pix_rowcol"]["obj"]; H = z["image"].shape[0]
    if not (4 <= rc[0] < H - 4 and 4 <= rc[1] < H - 4 and m["pix_depth"]["obj"] > 0): continue
    me_.CM = np.asarray(z["cm"], np.float64); P = np.asarray(m["world"]["obj"], np.float64); r = ps.MyPolicy._yc(me_, z["image"], P, key)
    if r is None: none += 1; continue
    dd = np.radians(r[0] - m["yaw"]) * K; E.append(np.degrees(abs(np.arctan2(np.sin(dd), np.cos(dd)))) / K)
    if r[1] is not None: C.append(np.linalg.norm(r[1] - P[:2]) * 100)
E = np.array(E); print(key, "n", len(E), "None", none, "中央 %.1f 度 25 度内 %.2f" % (np.median(E), (E < 25).mean()), ("中心 %.1fcm" % np.median(C)) if C else "")
