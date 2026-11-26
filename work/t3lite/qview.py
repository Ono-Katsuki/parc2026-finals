"""★ 11/16 測定: 摂動つきの画(gt_view 形式、本当のカメラ行列つき)に Qwen がどこを指すか。逆投影は本当の行列で行う(T3_CAMF の測定用の経路)= Qwen の点だけの誤差。
usage: MODEL=<掴む側> MODELP=<置く側> qview.py <npz のフォルダ>   終わりの印 QVIEW_DONE"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
R = Path.home() / "dev/PARC2026_pre"; SUB = R / "work/t3sub_g"; sys.path.insert(0, str(SUB)); import policy_server as PS
from transformers import AutoModelForImageTextToText, AutoProcessor
os.environ.setdefault("HF_HUB_OFFLINE", "1"); D = SUB / "model_weights"; P = PS.MyPolicy.__new__(PS.MyPolicy)
P.torch = torch; P.dev = "mps"; P.qdt = torch.float16; P.proc = AutoProcessor.from_pretrained(str(D / "qwen")); P.qwenf = None
ld = lambda n: AutoModelForImageTextToText.from_pretrained(n if n.startswith("/") else str(D / n), dtype=P.qdt).to(P.dev).eval()
mp, mq = os.environ.get("MODEL", "qwen"), os.environ.get("MODELP", "qwen_place"); P.qwen = ld(mp); P.qwenp = P.qwen if mq == mp else ld(mq)
P.cams = {k: np.array(v) for k, v in json.load(open(D / "cams.json")).items()}
P.room = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
P.room.load_state_dict(torch.load(D / "room.pt", map_location="cpu")); P.room.to(P.dev).eval()
import tempfile, collections
ROWS = []; cf = tempfile.mktemp(suffix=".json"); os.environ["T3_CAMF"] = cf; G = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); json.dump(np.asarray(z["cm"]).tolist(), open(cf, "w"))
    pk, pl, on = P._ask(np.asarray(z["image"], np.uint8).copy(), m["instruction"])[:3]; w = m["world"]
    a = 99. if pk is None else float(np.linalg.norm((pk - np.asarray(w["obj"]))[:2])) * 100; b = 99. if (pl is None or "tgt" not in w) else float(np.linalg.norm((pl - np.asarray(w["tgt"]))[:2])) * 100
    v = m["view"]; ks = ["全部", "視点 素" if v == [0, 0, 100, 0, 0] else "視点 あり", "見た目 素" if not m["vis"] else "見た目 変種", "ノイズ 無し" if not m["noise"] else "ノイズ あり"]
    if v == [0, 0, 100, 0, 0] and not m["vis"] and not m["noise"]: ks.append("全部 素")
    ks.append(f"重ね {int(v != [0, 0, 100, 0, 0]) + int(bool(m['vis'])) + int(bool(m['noise']))} 種")
    for k in ks: G[k].append((a, b, "tgt" in w))
    ROWS.append(dict(f=os.path.basename(f), task=m["task"], view=v, vis=m["vis"], noise=m["noise"], region=m.get("region"), pk=None if pk is None else pk.tolist(), pl=None if pl is None else pl.tolist(), obj=w["obj"], tgt=w.get("tgt"), a=a, b=b))
for k, X in G.items():
    E1 = np.array([x[0] for x in X]); E2 = np.array([x[1] for x in X if x[2]])
    print(f"{k:8s} n {len(E1):4d} 掴む 中央 {np.median(E1):5.1f}cm 3cm 以内 {(E1 < 3).mean():.2f} 10cm 超 {(E1 > 10).mean():.2f} | 置く 中央 {np.median(E2) if len(E2) else 0:5.1f}cm 3cm 以内 {(E2 < 3).mean() if len(E2) else 0:.2f}", flush=True)
if os.environ.get("QV_OUT"): json.dump(ROWS, open(os.environ["QV_OUT"], "w"))
print("QVIEW_DONE")
