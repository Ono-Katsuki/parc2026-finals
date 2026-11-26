#!/usr/bin/env python3
"""★ 11/20 通しの最初の画(xl の GT_DUMP)に視点の網を当て、その回の本当の視点(json の cond の v{水平}_{垂直}_{距離}_{端の回転 2 つ})・部屋と突き合わせる。
   pt_split.py の「網の分」が大きい本で、5 値のどれを外しているか・どの摂動(見た目・ノイズ)で外すかを見る。CPU で軽い。
   usage: cam_xl.py <名前(例 xl_u951)> [cam.pt(既定 work/t3sub_s6dx の中)] [何か → 1 本ずつ]"""
import sys, json, os, glob, collections, numpy as np, torch, torch.nn as nn
S = "work/t3lite/"; A = sys.argv[1]; CK = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".pt") else glob.glob("work/t3sub_s6dx/model_weights/**/cam.pt", recursive=True)[0]
ck = torch.load(CK, weights_only=False, map_location="cpu"); blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
class CN(nn.Module):
    def __init__(s, w=48): super().__init__(); s.f = nn.Sequential(blk(3, w), blk(w, w * 2), blk(w * 2, w * 4), blk(w * 4, w * 4), blk(w * 4, w * 4)); s.h = nn.Sequential(nn.Flatten(), nn.Linear(w * 4 * 16, 256), nn.GELU(), nn.Linear(256, 8))
    def forward(s, x): return s.h(s.f(x))
net = CN(); net.load_state_dict(ck["sd"]); net.eval(); RM = ["KITCHEN", "LIVING_ROOM", "STUDY"]; rows = []
for k in (0, 1):
    ra = json.load(open(f"{S}fxh/{A}_{k}.json")); ra = ra if isinstance(ra, list) else ra.get("rows", ra.get("episodes"))
    for r in ra:
        f = f"{S}xl/{A}_gt/{r['task'][:120]}_ep{r['ep']}.npz"
        if not os.path.exists(f): continue
        im = np.load(f, allow_pickle=True)["image"]
        with torch.no_grad(): y = net(torch.as_tensor(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float() / 255)[0].numpy()
        v = y[3:] * np.array([75., 15., 100., 10., 10.]); pr = [round(float(v[0])), (15 if v[1] > 7.5 else 0), round(float(v[2])) + 100, 2 * round(float(v[3]) / 2), 2 * round(float(v[4]) / 2)]
        c = r["cond"].split("|"); tv = [float(x) for x in [t for t in c if t[:1] == "v" and t[1:2].lstrip("-").isdigit()][0][1:].split("_")]
        tv[0] = tv[0] - 360 if tv[0] > 180 else tv[0]; tv[3] = tv[3] - 360 if tv[3] > 180 else tv[3]; tv[4] = tv[4] - 360 if tv[4] > 180 else tv[4]
        room = [w for w in RM if w in r["task"]][0]; d = [abs(a - b) for a, b in zip(pr, tv)]
        rows.append(dict(task=r["task"], ep=r["ep"], ok=bool(r["done"] and not r["collided"]), room=room, proom=RM[int(y[:3].argmax())], tv=tv, pr=pr, d=d, cond=r["cond"], raw=[float(x) for x in v]))
n = len(rows); D = np.array([o["d"] for o in rows]); bad = lambda o: o["room"] != o["proom"] or o["d"][0] > 3 or o["d"][1] > 0 or o["d"][2] > 8 or o["d"][3] > 1 or o["d"][4] > 1
print(f"{A}: {n} 本・部屋違い {sum(o['room'] != o['proom'] for o in rows)}・水平 3° 超 {(D[:, 0] > 3).sum()}・垂直違い {(D[:, 1] > 0).sum()}・距離 8% 超 {(D[:, 2] > 8).sum()}・端の回転(横)違い {(D[:, 3] > 1).sum()}・端の回転(縦)違い {(D[:, 4] > 1).sum()}・どれか外し {sum(bad(o) for o in rows)}(外した本の成功 {sum(o['ok'] for o in rows if bad(o))}、合った本の成功 {sum(o['ok'] for o in rows if not bad(o))}/{sum(not bad(o) for o in rows)})")
print("  本当の値の種類: 水平", dict(collections.Counter(o["tv"][0] for o in rows).most_common(8)), "垂直", dict(collections.Counter(o["tv"][1] for o in rows)), "端横", dict(collections.Counter(o["tv"][3] for o in rows)), "端縦", dict(collections.Counter(o["tv"][4] for o in rows)))
if len(sys.argv) > 2 and not sys.argv[-1].endswith(".pt"):
    for o in rows: print(f"  {o['task'][:52]:52s} ep{o['ep']} {int(o['ok'])} {'×' if bad(o) else '○'} 部屋 {o['proom'][:3]} 本当 {o['tv']} 網 {o['pr']} 生 {[round(x, 1) for x in o['raw']]} {o['cond'][:44]}")
