#!/usr/bin/env python3
"""★ 11/04 Qwen が目標を出し、道具(低レベルの P 制御)が動かす手。測定用(提出の判断はユーザー、規約の解釈はグレー)。観測は公式の 6 キーだけ。
   /reset の後の最初の画面で Qwen に聞く → 閉じる位置の上へ → 降りる → 閉じる → 上げる → 指の開きで掴めたか確かめ(だめなら開いてやり直し)→ 開く位置の上へ → 降りる → 開く → 上がる。
   --ver 3: pick/place(物の中心、向きなし) / --ver 4: close/rot/open(手先の位置と向き)。usage: qwen_tool.py --adapter A --ver 4 --port P"""
import argparse, json, re
import numpy as np, torch, msgpack, uvicorn
from fastapi import FastAPI, Request, Response
from PIL import Image
from scipy.spatial.transform import Rotation as Rt
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument("--adapter"); ap.add_argument("--ver", type=int, default=4); ap.add_argument("--port", type=int, default=8730); ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--hover", type=float, default=0.10); ap.add_argument("--tries", type=int, default=2); ap.add_argument("--gain", type=float, default=8.0); ap.add_argument("--replan", action="store_true", help="掴み損ねたら今の画面で聞き直す"); ap.add_argument("--instr-fix", default="work/evalcfg/r3_instr_fix.json")
a = ap.parse_args(); fix = json.load(open(a.instr_fix))
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
DEV = "cuda" if torch.cuda.is_available() else "mps"; DT = torch.bfloat16 if DEV == "cuda" else torch.float16   # ★ 11/04 Mac でも測る(fla が無いので予備の実装 = 答えは少し変わる、目安)
vm = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(a.model, dtype=DT).to(DEV), a.adapter).merge_and_unload().eval()
Q3 = lambda i: (f"The robot must do this task: \"{i}\". Where must the robot grasp first, and where must it place that object? Answer only JSON with world coordinates in millimeters: {{\"object\": <name>, \"pick\": [x, y, z], \"place\": [x, y, z] or null}}.")
Q4 = lambda i: (f"The robot must do this task: \"{i}\". Give the gripper pose to close on the first object, and the gripper position to release it. Answer only JSON, millimeters and milliradians in world coordinates: {{\"close\": [x, y, z], \"rot\": [a, b, c], \"open\": [x, y, z]}}.")
def ask(im, ins):
    q = (Q4 if a.ver == 4 else Q3)(ins)
    t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[t], images=[Image.fromarray(np.ascontiguousarray(im[::-1, ::-1])).resize((448, 448))], return_tensors="pt").to(DEV); x["pixel_values"] = x["pixel_values"].to(DT)
    with torch.no_grad():
        ans = proc.batch_decode(vm.generate(**x, max_new_tokens=70, do_sample=False)[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    def v(key):
        g = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
        return np.array([float(g.group(k)) / 1000 for k in (1, 2, 3)]) if g else None
    print("Qwen:", ins[:50], ans[:100].replace("\n", " "), flush=True)
    if a.ver == 4:
        return v("close"), v("rot"), v("open")
    p = v("pick"); return (None if p is None else p + [0, 0, 0.02]), None, v("place")
app = FastAPI(); S = {}
def reset(ins=""):
    S.update(ins=ins, plan=None, ph="above", n=0, tries=0, z_up=None)
reset()
@app.get("/health")
def h(): return {"status": "ok"}
@app.post("/reset")
async def r(request: Request):
    b = await request.body(); i = json.loads(b).get("instruction", "") if b else ""; reset(fix.get(i, i)); return {"status": "ok"}
def go(e, q, t, rv, g, tol=0.02):
    d = t - e; v = np.clip(d * a.gain, -1, 1); w = np.zeros(3)
    if rv is not None:
        w = np.clip((Rt.from_rotvec(rv) * Rt.from_quat(q).inv()).as_rotvec() / 0.5, -1, 1)
    return np.concatenate([v, w, [g]]).astype(np.float32), np.linalg.norm(d) < tol
@app.post("/act")
async def act(request: Request):
    raw = msgpack.unpackb(await request.body(), raw=False)
    ob = {k: np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]) for k, v in raw.items()}
    e, q, gq = ob["robot0_eef_pos"].astype(np.float64), ob["robot0_eef_quat"].astype(np.float64), float(ob["robot0_gripper_qpos"][0])
    if S["plan"] is None:
        S["plan"] = ask(np.asarray(ob["agentview_image"], np.uint8), S["ins"])
    c, rv, o = S["plan"]; ph = S["ph"]; S["n"] += 1; up = np.array([0, 0, a.hover])
    if c is None:
        A = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
    elif ph == "above":
        A, ok = go(e, q, c + up, rv, -1)
        if ok or S["n"] > 60: S["ph"], S["n"] = "down", 0
    elif ph == "down":
        A, ok = go(e, q, c, rv, -1, 0.012)
        if ok or S["n"] > 30: S["ph"], S["n"] = "close", 0
    elif ph == "close":
        A = np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
        if S["n"] > 12: S["ph"], S["n"] = "lift", 0
    elif ph == "lift":
        A, ok = go(e, q, c + up * 1.5, rv, 1)
        if ok or S["n"] > 30:
            if gq > 0.0035: S["ph"], S["n"] = "carry", 0   # 指が閉じ切っていない = 何か掴んでいる
            elif S["tries"] + 1 < a.tries: S["tries"] += 1; S["ph"], S["n"] = "reopen", 0
            else: S["ph"] = "end"
    elif ph == "reopen":
        A = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
        if S["n"] > 8:
            S["ph"], S["n"] = "above", 0
            if a.replan: S["plan"] = None
    elif ph == "carry":
        if o is None: A, _ = go(e, q, e, rv, 1)
        else:
            A, ok = go(e, q, o + up * 1.5, rv, 1)
            if ok or S["n"] > 60: S["ph"], S["n"] = "lower", 0
    elif ph == "lower":
        A, ok = go(e, q, o, rv, 1, 0.012)
        if ok or S["n"] > 30: S["ph"], S["n"] = "release", 0
    elif ph == "release":
        A = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
        if S["n"] > 10: S["ph"], S["n"] = "end", 0
    else:
        A, _ = go(e, q, e + [0, 0, 0.05], None, -1)
    return Response(content=msgpack.packb({"data": A.tobytes()}, use_bin_type=True), media_type="application/x-msgpack")
print("Qwen 道具の手", a.port, flush=True)
uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
