"""置き終えた後の画面に、いまの Qwen(掴む側 1 本だけ読む)がどの物を指すか(学習し直しが要るかの切り分け・測定専用)。usage: qtwo.py 画像の npz のフォルダ"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
R = Path.home() / "dev/PARC2026_pre"; SUB = R / "work/t3sub_q"; sys.path.insert(0, str(SUB)); import policy_server as PS
from transformers import AutoModelForImageTextToText, AutoProcessor
os.environ.setdefault("HF_HUB_OFFLINE", "1"); D = SUB / "model_weights"; P = PS.MyPolicy.__new__(PS.MyPolicy)
P.torch = torch; P.dev = "mps"; P.qdt = torch.float16; P.proc = AutoProcessor.from_pretrained(str(D / "qwen"))
P.qwen = AutoModelForImageTextToText.from_pretrained(str(D / os.environ.get("MODEL", "qwen")), dtype=P.qdt).to(P.dev).eval(); P.qwenp = P.qwen
P.cams = {k: np.array(v) for k, v in json.load(open(D / "cams.json")).items()}
P.room = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
P.room.load_state_dict(torch.load(D / "room.pt", map_location="cpu")); P.room.to(P.dev).eval()
INS = os.environ.get("INS"); hit = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f, allow_pickle=True); objs = z["objs"].item(); cur = str(z["cur"]); ins = INS or str(z["ins"])
    pk, pl, on = P._ask(np.asarray(z["img"], np.uint8).copy(), ins)
    if pk is None: print(Path(f).stem[-8:], "答えなし"); continue
    d = {k: float(np.linalg.norm((pk - v)[:2])) for k, v in objs.items()}; near = min(d, key=d.get); kind = "置いた物" if near == cur else "残りの物"
    hit[kind] = hit.get(kind, 0) + 1; print(Path(f).stem[-8:], f"t{int(z['t'])} 物 {on!r} 近いのは {near[:16]}({kind}) {d[near]*100:.1f}cm | もう一方 {max(d.values())*100:.1f}cm | 置き場 " + ("-" if pl is None else " ".join(f"{k[:10]} {np.linalg.norm((pl - v)[:2])*100:.1f}" for k, v in z["tgts"].item().items())), flush=True)
print("QTWO_DONE", hit)
