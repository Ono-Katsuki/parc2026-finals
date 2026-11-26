"""★ 11/03 ユーザーの指示→ Qwen3.5-0.8B(画像も読む)に最初の画像と指示文を見せ、掴む物の位置を答えさせる試し。
   手本の 1 コマ目(正面、上下左右を正立に直して 448 に拡大)で、答えの枠を描いて並べる。usage: python vlm_probe.py <out.png> <npz...>"""
import json, re, sys, time
import numpy as np, torch
from PIL import Image, ImageDraw
sys.path.insert(0, "oft_gpu"); import t3lite
from transformers import AutoModelForImageTextToText, AutoProcessor
M = "Qwen/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float16).to("mps").eval()
fix = json.load(open("work/evalcfg/r3_instr_fix.json"))
tiles = []
for f in sys.argv[2:]:
    d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"])); ins = fix.get(m.get("instruction", ""), m.get("instruction", ""))
    im = Image.fromarray(t3lite._frames(d["front_0"], [0])[0][::-1, ::-1].copy()).resize((448, 448))
    q = (f"Task: \"{ins}\". Which object must the robot pick up first? "
         "Answer with the object name and its bounding box in JSON: {\"object\": ..., \"bbox_2d\": [x1, y1, x2, y2]}.")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=[im], return_tensors="pt").to("mps")
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(**x, max_new_tokens=80, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    print(f"{time.time() - t0:.1f}s | {ins} | {ans!r}", flush=True)
    dr = ImageDraw.Draw(im); nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", ans.split("bbox_2d")[-1])[:4]] if "bbox_2d" in ans else []
    if len(nums) == 4:
        sc = 448 / 1000 if max(nums) > 448 else 1.0   # Qwen3 系は 0〜1000 の相対座標
        dr.rectangle([v * sc for v in nums], outline=(255, 0, 0), width=3)
    dr.text((4, 4), ins[:60], fill=(255, 255, 0))
    tiles.append(im)
W = 4; H = (len(tiles) + W - 1) // W
can = Image.new("RGB", (448 * W, 448 * H))
for i, t in enumerate(tiles):
    can.paste(t, ((i % W) * 448, (i // W) * 448))
can.resize((224 * W, 224 * H)).save(sys.argv[1])
