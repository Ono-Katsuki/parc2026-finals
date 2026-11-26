"""11/14 測定: 聞き直す時点の画面(midgt 形式の npz)に Qwen がどこを指すか。掴む側 MODEL・置く側 MODELP(既定は提出の形 g17 の qwen / qwen_place。LoRA を焼いたフォルダの絶対パスも可)。
usage: qreq.py <npz のフォルダ> [課題名の部分一致]   終わりの印 QREQ_DONE"""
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
E1, E2 = [], []; lim = int(os.environ.get("LIM", 9999))
for f in sorted(glob.glob(sys.argv[1] + "/*.npz"))[:lim]:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
    if len(sys.argv) > 2 and sys.argv[2] not in m["task"]: continue
    pk, pl, on = P._ask(np.asarray(z["image"], np.uint8).copy(), m["instruction"])[:3]; w = m["world"]
    a = 99. if pk is None else float(np.linalg.norm((pk - np.asarray(w["obj"]))[:2])) * 100; b = 99. if pl is None else float(np.linalg.norm((pl - np.asarray(w["tgt"]))[:2])) * 100
    E1.append(a); E2.append(b); print(f"{m['task'][:34]} ep{m['ep']} t{m['t']} 物 {on!r:22s} 正 {m['obj_name'][:18]:18s} 掴む {a:5.1f}cm 置く {b:5.1f}cm", flush=True)
E1, E2 = np.array(E1), np.array(E2)
print(f"QREQ_DONE n {len(E1)} 掴む 中央 {np.median(E1):.1f}cm 3cm 以内 {(E1 < 3).sum()} | 置く 中央 {np.median(E2):.1f}cm 3cm 以内 {(E2 < 3).sum()} | 両方 3cm 以内 {((E1 < 3) & (E2 < 3)).sum()}")
