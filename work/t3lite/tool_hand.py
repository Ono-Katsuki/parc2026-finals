"""★ 11/04 道具で動かす手の上限(ユーザーの指示)。提出物ではなく測定用。
   本当の位置(測定側が /oracle で物と置き場所を毎手渡す)で: 物の上へ → 降りる → 閉じる → 持ち上げる(上がらなければ開いてやり直す)→ 置き場所の上へ → 降りる → 開く → 上がる。
   上限が低ければ Qwen に道具を使わせる案は要らない。usage: python tool_hand.py --port P [--hover 0.10] [--grasp-dz 0.02] [--tries 3]"""
import argparse, json
import numpy as np, msgpack, uvicorn
from scipy.spatial.transform import Rotation as Rt
from fastapi import FastAPI, Request, Response
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8720); ap.add_argument("--hover", type=float, default=0.10); ap.add_argument("--grasp-dz", type=float, default=0.02)
ap.add_argument("--place-dz", type=float, default=0.06); ap.add_argument("--tries", type=int, default=3); ap.add_argument("--gain", type=float, default=8.0); ap.add_argument("--noise", type=float, default=0.0, help="試行ごとの位置の誤差 σ(m、xy)= Qwen の誤差の見立て")
ap.add_argument("--down-n", type=int, default=0); ap.add_argument("--yaw", type=int, default=0)   # ★ 11/05 物の向きに指を合わせる(90° の倍数は区別しない → やり直しで 90° 変える)
a = ap.parse_args(); app = FastAPI(); S = {}; RNG = np.random.default_rng(0)


def reset():
    S.update(q=None, q0=None, hold=None, oq=None, ph="above", n=0, tries=0, obj=None, tgt=None, z0=None, close_q=None, err=np.r_[RNG.normal(0, a.noise, 2), 0], err2=np.r_[RNG.normal(0, 2 * a.noise, 2), 0], real=None)


reset()
@app.get("/health")
def health(): return {"status": "ok"}
@app.post("/reset")
async def r(request: Request): reset(); return {"status": "ok"}
@app.post("/oracle")
async def orc(request: Request):
    d = json.loads(await request.body()); S["real"] = np.array(d["obj"]); S["obj"] = S["real"] + S["err"]; S["tgt"] = np.array(d["tgt"]) + S["err2"] if d.get("tgt") else None
    if S["z0"] is None: S["z0"] = float(S["obj"][2])
    S["oq"] = d.get("quat")
    return {"status": "ok"}


def go(e, t, g, tol=0.012):
    d = t - e; v = np.clip(d * a.gain, -1, 1)
    w = np.zeros(3)
    if a.yaw and S.get("q") is not None and S.get("oq") is not None:
        if S.get("q0") is None: S["q0"] = Rt.from_quat(S["q"])
        if S.get("hold") is None or S["ph"] in ("above", "down"):
            y = Rt.from_quat(S["oq"]).as_euler("zyx")[0]; y = (y + np.pi / 4) % (np.pi / 2) - np.pi / 4 + S["tries"] * np.pi / 2
            S["hold"] = Rt.from_euler("z", y) * S["q0"]
        w = np.clip((S["hold"] * Rt.from_quat(S["q"]).inv()).as_rotvec() / 0.5, -1, 1)
    return np.concatenate([v, w, [g]]).astype(np.float32), np.linalg.norm(d) < tol


@app.post("/act")
async def act(request: Request):
    raw = msgpack.unpackb(await request.body(), raw=False)
    e = np.frombuffer(raw["robot0_eef_pos"]["data"], dtype=np.dtype(raw["robot0_eef_pos"]["dtype"])).astype(np.float64)
    S["q"] = np.frombuffer(raw["robot0_eef_quat"]["data"], dtype=np.dtype(raw["robot0_eef_quat"]["dtype"])).astype(np.float64)
    o, ph = S["obj"], S["ph"]; S["n"] += 1
    if o is None:
        act_ = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
    elif ph == "above":
        act_, ok = go(e, o + [0, 0, a.hover], -1, 0.02)
        if ok or S["n"] > 60: S["ph"], S["n"] = "down", 0
    elif ph == "down":
        act_, ok = go(e, o + [0, 0, a.grasp_dz], -1, 0.012)
        S["zs"] = (S.get("zs") or [])[-5:] + [float(e[2])]
        stalled = S["n"] > 8 and len(S["zs"]) >= 6 and abs(S["zs"][0] - S["zs"][-1]) < 0.002   # ★ 11/05 回数の打ち切りだと高さ 15cm で物の上の空中で閉じていた → 止まったら閉じる
        if ok or stalled or S["n"] > (a.down_n if a.down_n else 25):
            S["ph"], S["n"], S["zs"] = "close", 0, []
    elif ph == "close":
        act_ = np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
        if S["n"] > 12: S["ph"] = "lift"; S["n"] = 0
    elif ph == "lift":
        act_, ok = go(e, np.array([e[0], e[1], S["z0"] + a.hover + 0.05]), 1)
        if ok or S["n"] > 30:
            if S["real"][2] - S["z0"] > 0.03: S["ph"], S["n"] = "carry", 0
            elif S["tries"] + 1 < a.tries: S["tries"] += 1; S["ph"] = "open_retry"; S["n"] = 0
            else: S["ph"] = "end"
    elif ph == "open_retry":
        act_ = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
        if S["n"] > 8: S["ph"] = "above"
    elif ph == "carry":
        t = S["tgt"]
        if t is None: act_, _ = go(e, e, 1)
        else:
            act_, ok = go(e, np.array([t[0], t[1], S["z0"] + a.hover + 0.05]), 1, 0.02)
            if ok or S["n"] > 60: S["ph"], S["n"] = "lower", 0
    elif ph == "lower":
        t = S["tgt"]; act_, ok = go(e, t + [0, 0, a.place_dz + (e[2] - S["real"][2])], 1, 0.015)
        if ok or S["n"] > 30: S["ph"], S["n"] = "release", 0
    elif ph == "release":
        act_ = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
        if S["n"] > 10: S["ph"] = "up"
    else:
        act_, _ = go(e, np.array([e[0], e[1], S["z0"] + a.hover + 0.1]), -1)
    return Response(content=msgpack.packb({"data": act_.tobytes()}, use_bin_type=True), media_type="application/x-msgpack")
uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
