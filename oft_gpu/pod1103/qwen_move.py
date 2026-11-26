#!/usr/bin/env python3
"""★ 11/04 v5 のサーバ: 8 手ごとに Qwen に聞き、答えの移動量へ P 制御で動く(主指令は Qwen、道具は低レベルの追従だけ)。観測は公式の 6 キー。usage: qwen_move.py --adapter A --port P"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, torch, msgpack, uvicorn
from fastapi import FastAPI, Request, Response
from PIL import Image
from scipy.spatial.transform import Rotation as Rt
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument("--adapter"); ap.add_argument("--port", type=int, default=8740); ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--every", type=int, default=8); ap.add_argument("--gain", type=float, default=8.0)
ap.add_argument("--instr-fix", default="/work/kit/work/evalcfg/r3_instr_fix.json"); a = ap.parse_args(); fix = json.load(open(a.instr_fix))
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
vm = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda(), a.adapter).merge_and_unload().eval()
def Q(ins, gq):
    return (f"The robot must do this task: \"{ins}\". The fingers are {'closed on something' if gq < 0.03 else 'open'}. From these front and wrist camera views, give the next gripper move. "
            "Answer only JSON, millimeters and milliradians: {\"move\": [dx, dy, dz], \"rot\": [a, b, c], \"grip\": \"open\" or \"close\"}.")
def ask(f, w, ins, gq):
    t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": Q(ins, gq)}]}], add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[t], images=[Image.fromarray(np.ascontiguousarray(f[::-1, ::-1])).resize((448, 448)), Image.fromarray(np.ascontiguousarray(w[::-1, ::-1])).resize((224, 224))], return_tensors="pt").to("cuda"); x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
    with torch.no_grad():
        ans = proc.batch_decode(vm.generate(**x, max_new_tokens=60, do_sample=False)[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    def v(k):
        g = re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
        return np.array([float(g.group(i)) / 1000 for i in (1, 2, 3)]) if g else None
    return v("move"), v("rot"), (1.0 if '"close"' in ans else -1.0)
app = FastAPI(); S = {"ins": "", "n": 0, "t": None, "rv": None, "g": -1.0}
@app.get("/health")
def h(): return {"status": "ok"}
@app.post("/reset")
async def r(request: Request):
    b = await request.body(); i = json.loads(b).get("instruction", "") if b else ""; S.update(ins=fix.get(i, i), n=0, t=None, rv=None, g=-1.0); return {"status": "ok"}
@app.post("/act")
async def act(request: Request):
    raw = msgpack.unpackb(await request.body(), raw=False)
    o = {k: np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]) for k, v in raw.items()}
    e, q, gq = o["robot0_eef_pos"].astype(np.float64), o["robot0_eef_quat"].astype(np.float64), float(o["robot0_gripper_qpos"][0])
    if S["n"] % a.every == 0:
        mv, rv, g = ask(np.asarray(o["agentview_image"], np.uint8), np.asarray(o["robot0_eye_in_hand_image"], np.uint8), S["ins"], 2 * gq)
        if mv is not None: S["t"] = e + mv
        S["rv"], S["g"] = rv, g
    S["n"] += 1
    d = (S["t"] - e) if S["t"] is not None else np.zeros(3); v = np.clip(d * a.gain, -1, 1); w = np.zeros(3)
    if S["rv"] is not None: w = np.clip((Rt.from_rotvec(S["rv"]) * Rt.from_quat(q).inv()).as_rotvec() / 0.5, -1, 1)
    return Response(content=msgpack.packb({"data": np.concatenate([v, w, [S["g"]]]).astype(np.float32).tobytes()}, use_bin_type=True), media_type="application/x-msgpack")
print("Qwen 移動の手", a.port, flush=True); uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
