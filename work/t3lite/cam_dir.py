#!/usr/bin/env python3
"""★ 11/20 cam_gen7.py の画(視点の本当の値と本当の行列つき)に視点の網を当てて突き合わせる。提出サーバの _camm と同じ組み立てで行列にし、
   物・置き先の本当の画素を本当の高さで逆投影したときの水平のずれ(cm)= 網の分 を出す。CPU で軽い。
   usage: cam_dir.py <置き場> [cam.pt(既定 work/t3sub_s6dx の中)] [x → 条件ごとの内訳]"""
import sys, json, glob, re, collections, numpy as np, torch, torch.nn as nn
D = sys.argv[1]; CK = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".pt") else glob.glob("work/t3sub_s6dx/model_weights/**/cam.pt", recursive=True)[0]
ck = torch.load(CK, weights_only=False, map_location="cpu"); blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
class CN(nn.Module):
    def __init__(s, w=48): super().__init__(); s.f = nn.Sequential(blk(3, w), blk(w, w * 2), blk(w * 2, w * 4), blk(w * 4, w * 4), blk(w * 4, w * 4)); s.h = nn.Sequential(nn.Flatten(), nn.Linear(w * 4 * 16, 256), nn.GELU(), nn.Linear(256, 8))
    def forward(s, x): return s.h(s.f(x))
net = CN(); net.load_state_dict(ck["sd"]); net.eval(); RM = ["KITCHEN", "LIVING_ROOM", "STUDY"]; FOV = ck["fovy"]; DEF = ck["def"]
def camm(y, H=128, W=128):   # policy_server._camm と同じ
    v = y[3:] * np.array([75., 15., 100., 10., 10.]); h, vt, sc, er, ev = round(float(v[0])), (15 if v[1] > 7.5 else 0), round(float(v[2])) + 100, 2 * round(float(v[3]) / 2), 2 * round(float(v[4]) / 2)
    p0, q0 = DEF[RM[int(y[:3].argmax())]]; w, x, yy, z = q0; c0 = np.array([0, 0, 0.8])
    R = np.array([[1-2*(yy*yy+z*z), 2*(x*yy-z*w), 2*(x*z+yy*w)], [2*(x*yy+z*w), 1-2*(x*x+z*z), 2*(yy*z-x*w)], [2*(x*z-yy*w), 2*(yy*z+x*w), 1-2*(x*x+yy*yy)]]); p = np.array(p0, float)
    def ry(d): a = np.radians(-d); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    def rz(d): a = np.radians(d); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    if vt: R = ry(vt) @ R; p = ry(vt) @ (p - c0) + c0
    R = rz(h) @ R; p = rz(h) @ p; p = c0 + (p - c0) * sc / 100; R = ry(ev) @ rz(er) @ R
    f = 0.5 * H / np.tan(np.radians(FOV) / 2); K = np.eye(4); K[0, 0] = K[1, 1] = f; K[0, 2] = W / 2; K[1, 2] = H / 2
    T = np.eye(4); T[:3, :3] = R @ np.diag([1., -1., -1.]); T[:3, 3] = p; return K @ np.linalg.inv(T), [h, vt, sc, er, ev]
def back(CM, u, v, z):
    A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z+CM[1,3]-v*CM[2,3]]); return np.linalg.solve(A, b)
rows = []
for f in sorted(glob.glob(D + "/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); im = z["image"]
    with torch.no_grad(): y = net(torch.as_tensor(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float() / 255)[0].numpy()
    CM, pr = camm(y); tv = m.get("view", [0, 0, 100, 0, 0]); d = [abs(a - b) for a, b in zip(pr, tv)]; e = {}
    for kk in ("obj", "tgt"):
        if kk not in m.get("world", {}) or kk not in m.get("pix_rowcol", {}): continue
        w = m["world"][kk]; row, col, dep = (list(m["pix_rowcol"][kk]) + [m.get("pix_depth", {}).get(kk, 1.0)])[:3]
        if dep <= 0 or not (0 <= row < 128 and 0 <= col < 128): continue
        try: e[kk] = float(np.linalg.norm(back(CM, col, row, w[2]) - np.asarray(w[:2])) * 100)
        except Exception: e[kk] = 99.0
    c = m.get("cond", "").split("|"); nz = [int(t[1:]) for t in c if re.fullmatch(r"n\d+", t)]; home = max(abs(a - b) for a, b in zip(m["q"], [0, -0.161, 0, -2.445, 0, 2.227, 0.785])) < 0.15 if "q" in m else None
    rows.append(dict(task=m["task"], room=[w for w in RM if w in m["task"]][0], proom=RM[int(y[:3].argmax())], tv=tv, pr=pr, d=d, e=e, nz=(nz[0] - 1) // 10 if nz else -1, home=home, init=m.get("init", ["?"])[0],
                     vk="距離" if tv[2] != 100 else "端回転" if (tv[3] or tv[4]) else "垂直+水平" if tv[1] else "水平" if tv[0] else "既定"))
bad = lambda o: o["room"] != o["proom"] or o["d"][0] > 3 or o["d"][1] > 0 or o["d"][2] > 8 or o["d"][3] > 1 or o["d"][4] > 1
def line(R, name):
    if not R: return
    E = [o["e"]["obj"] for o in R if "obj" in o["e"]]; Et = [o["e"]["tgt"] for o in R if "tgt" in o["e"]]; Dm = np.array([o["d"] for o in R])
    print(f"{name}: {len(R)} 枚・どれか外し {sum(bad(o) for o in R)}({100 * sum(bad(o) for o in R) / len(R):.0f}%)・部屋違い {sum(o['room'] != o['proom'] for o in R)}・水平 3° 超 {(Dm[:, 0] > 3).sum()}・垂直 {(Dm[:, 1] > 0).sum()}・距離 8% 超 {(Dm[:, 2] > 8).sum()}・端 {((Dm[:, 3] > 1) | (Dm[:, 4] > 1)).sum()}"
          + (f" | 物の逆投影 中央 {np.median(E):.1f}cm 3cm 超 {sum(x > 3 for x in E)}/{len(E)} 6cm 超 {sum(x > 6 for x in E)}" if E else "") + (f" | 置き先 中央 {np.median(Et):.1f}cm 3cm 超 {sum(x > 3 for x in Et)}/{len(Et)}" if Et else ""))
line(rows, D.rstrip("/").split("/")[-1])
if len(sys.argv) > 2 and not sys.argv[-1].endswith(".pt"):
    for key, lab in (("home", "腕ホーム"), ("init", "init"), ("vk", "視点"), ("nz", "ノイズ"), ("room", "部屋")):
        for val in sorted(set(o[key] for o in rows), key=str): line([o for o in rows if o[key] == val], f"  {lab}={val}")
