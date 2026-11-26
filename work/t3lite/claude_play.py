#!/usr/bin/env python3
"""★ 11/06 「Claude がゲームのように解けるか」の測定(ユーザー発案)。提出にも学習にも使わない。
   Claude は画像(128×128、公式と同じ大きさを拡大)と手先の状態だけを見て「次の位置・開閉」を指示し、単純な P 追従が動かす。物体の本当の位置は /end まで出さない。
   課題は work/t3_u55 + init、ep 0、contact guard 有効、300 step 上限。補助: 画面の点 + 高さ z → 世界座標(カメラ行列。カメラの摂動なしの条件だから使える)。
   usage: python claude_play.py [port]   /start {"task":部分一致,"ep":0} /look /move {"x","y","z"} か {"px","py","z"}, "grip":-1|1, "max":60, "tol":0.012, "yaw_deg":0 /wait {"n":10,"grip":1} /end"""
import json, re, sys, os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as Rt
R = Path(__file__).resolve().parents[2]; FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
for _p in (R, R / "work", FIN): sys.path.insert(0, str(_p))
os.environ.setdefault("MUJOCO_GL", "glfw")
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard()
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
OUT = R / "work/t3lite/play"; CAM = 128; S = {}; GAIN = 8.0; MAXS = 300; SC = 5
def state():
    o = S["obs"]; return {"eef": np.round(o["robot0_eef_pos"], 4).tolist(), "quat": np.round(o["robot0_eef_quat"], 3).tolist(), "finger": round(float(o["robot0_gripper_qpos"][0]), 4), "step": S["st"], "left": MAXS - S["st"], "done": S["done"]}
def to_disp(p):   # 世界 → 表示の画素(180° 回した画像)
    g = project_points_from_world_to_camera(np.asarray(p, float)[None], S["M"], CAM, CAM)[0]; return float(CAM - 1 - g[1]), float(g[0])
def from_disp(px, py, z):   # 表示の画素 + 高さ → 世界
    gc, gr = CAM - 1 - px, py; M = S["M"]
    # u = (M0·X)/(M3·X) の形を x,y で解く。project の戻りは (row, col)
    x = np.array([0, 0, z, 1.0]); a = []; b = []
    for val, row in ((gc, 0), (gr, 1)):
        a.append([M[row,0]-val*M[3,0], M[row,1]-val*M[3,1]]); b.append(-(M[row,2]-val*M[3,2])*z-(M[row,3]-val*M[3,3]))
    xy = np.linalg.solve(np.array(a), np.array(b)); return np.array([xy[0], xy[1], z])
def track(g):
    op = np.asarray(S["obs"].get(S["obj"] + "_pos", S["o0"])); S["lift"] = max(S["lift"], float(op[2] - S["o0"][2])); S["eemin"] = min(S["eemin"], float(np.linalg.norm(np.asarray(S["obs"]["robot0_eef_pos"]) - op)))
    for n, p0 in S["init"].items():
        c = S["obs"].get(n + "_pos")
        if c is not None: S["disp"][n] = max(S["disp"].get(n, 0.0), float(np.abs(np.asarray(c) - p0).sum()))
def step(a):
    if S["done"] or S["st"] >= MAXS: return False
    S["obs"], _, d, _ = S["env"].step(np.asarray(a, float)); S["st"] += 1; S["done"] = bool(d); track(a[6]); return True
def look():
    o = S["obs"]; im = np.ascontiguousarray(np.asarray(o["agentview_image"], np.uint8)[::-1, ::-1])
    p = Image.fromarray(im).resize((CAM*SC, CAM*SC), Image.BICUBIC); d = ImageDraw.Draw(p)
    for v in range(0, CAM, 16):
        d.line([(v*SC,0),(v*SC,CAM*SC)], fill=(255,255,255), width=1); d.line([(0,v*SC),(CAM*SC,v*SC)], fill=(255,255,255), width=1); d.text((v*SC+2,1), str(v), fill=(255,255,0)); d.text((1,v*SC+2), str(v), fill=(255,255,0))
    ex, ey = to_disp(o["robot0_eef_pos"]); d.line([(ex*SC-8,ey*SC),(ex*SC+8,ey*SC)], fill=(255,0,0), width=2); d.line([(ex*SC,ey*SC-8),(ex*SC,ey*SC+8)], fill=(255,0,0), width=2)
    p.save(OUT / "front.png")
    w = np.ascontiguousarray(np.asarray(o["robot0_eye_in_hand_image"], np.uint8)[::-1, ::-1]); Image.fromarray(w).resize((CAM*SC, CAM*SC), Image.BICUBIC).save(OUT / "wrist.png")
    return dict(state(), eef_px=[round(ex,1), round(ey,1)], front=str(OUT / "front.png"), wrist=str(OUT / "wrist.png"))
def start(q):
    ms = sorted(p for p in (R / "work/t3_u55").glob("*.bddl") if q["task"] in p.stem)
    if len(ms) != 1: return {"error": "一致 %d" % len(ms), "cands": [p.stem for p in ms][:10]}
    bp = ms[0]; ep = int(q.get("ep", 0)); text = bp.read_text()
    if S.get("env"): S["env"].close()
    lang = " ".join(re.search(r"\(:language\s+(.*?)\)\s*\n", text, re.S).group(1).split())
    ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=CAM, camera_widths=CAM); obs = env.reset()
    ip = R / "work/t3_u55_init" / f"{bp.stem}.pruned_init"; inits = torch.load(ip, weights_only=False) if ip.exists() else None
    if inits is not None and len(inits): env.sim.set_state_from_flattened(np.asarray(inits[ep % len(inits)])); env.sim.forward()
    for _ in range(10): obs, _, _, _ = env.step(np.zeros(env.robots[0].action_dim))
    gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S).group(1))
    S.update(env=env, obs=obs, st=0, done=False, task=bp.stem, ep=ep, obj=gm[0][0] if gm else "", lift=0.0, eemin=9.9, disp={}, M=get_camera_transform_matrix(env.sim, "agentview", CAM, CAM),
             o0=np.asarray(obs.get((gm[0][0] if gm else "") + "_pos", np.zeros(3))).copy(), init={k[:-4]: np.asarray(obs[k]).copy() for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}, log=[], lang=lang)
    return dict(look(), instruction=lang, has_init=inits is not None)
def move(q):
    if "px" in q: t = from_disp(float(q["px"]), float(q["py"]), float(q["z"]))
    else: t = np.array([q["x"], q["y"], q["z"]], float)
    if q.get("dz"): t[2] += float(q["dz"])
    g = float(q.get("grip", -1)); tol = float(q.get("tol", 0.012)); mx = int(q.get("max", 60)); n = 0; rv = None
    if q.get("yaw_deg"):
        rv = (Rt.from_euler("z", float(q["yaw_deg"]), degrees=True) * Rt.from_quat(S["obs"]["robot0_eef_quat"])).as_rotvec()
    while n < mx:
        e = np.asarray(S["obs"]["robot0_eef_pos"], float); d = t - e; w = np.zeros(3)
        if rv is not None: w = np.clip((Rt.from_rotvec(rv) * Rt.from_quat(S["obs"]["robot0_eef_quat"]).inv()).as_rotvec() / 0.5, -1, 1)
        if np.linalg.norm(d) < tol and (rv is None or np.abs(w).max() < 0.1): break
        if not step(np.concatenate([np.clip(d * GAIN, -1, 1), w, [g]])): break
        n += 1
    S["log"].append(dict(q, t=np.round(t,3).tolist(), n=n)); return dict(look(), target=np.round(t, 4).tolist(), used=n)
def wait(q):
    n = 0; g = float(q.get("grip", -1))
    while n < int(q.get("n", 10)) and step([0, 0, 0, 0, 0, 0, g]): n += 1
    S["log"].append(dict(q, n=n)); return dict(look(), used=n)
def end(q):
    col = {k: round(v, 4) for k, v in S["disp"].items() if v > 0.001}
    r = dict(task=S["task"], ep=S["ep"], instruction=S["lang"], done=S["done"], collided=col, success=bool(S["done"] and not col), steps=S["st"], lift=round(S["lift"],3), ee_min=round(S["eemin"],3), moves=len(S["log"]), log=S["log"])
    with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {k: r[k] for k in r if k != "log"}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"); fn = {"/start": start, "/look": lambda _: look(), "/move": move, "/wait": wait, "/end": end}[self.path]
        try: out = fn(q)
        except Exception as e: out = {"error": f"{type(e).__name__}: {e}"}
        b = json.dumps(out, ensure_ascii=False).encode(); self.send_response(200); self.end_headers(); self.wfile.write(b)
print("play ready", flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8780), H).serve_forever()
