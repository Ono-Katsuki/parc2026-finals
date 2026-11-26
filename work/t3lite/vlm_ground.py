"""★ 11/04 位置当ての比べ(ユーザーの指示): u40 の最初の画面(work/t3lite/gt_u40、正解は sim の投影)で、
   指示文の最初に掴む物の枠を答えさせ、枠の中心と正解の距離(生の 128px)・枠に入ったかを数える。
   usage: python vlm_ground.py <モデル 例 Qwen/Qwen3.5-2B> <向き raw|rot180> [--limit N]"""
import glob, json, re, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
M, ORI = sys.argv[1], sys.argv[2]; LIM = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
dev = "cuda" if torch.cuda.is_available() else "mps"
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16 if dev == "cuda" else torch.float16).to(dev).eval()
AD = sys.argv[sys.argv.index("--adapter") + 1] if "--adapter" in sys.argv else ""
if AD:   # ★ 11/04 軽いチューニングの LoRA(vlm_ft.py)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, AD).merge_and_unload().eval()
fs = sorted(glob.glob("work/t3lite/gt_u40/*.npz")); fs = fs[:LIM] if LIM else fs
res = []; t0 = time.time()
for f in fs:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    img = raw[::-1, ::-1] if ORI == "rot180" else raw
    im = Image.fromarray(np.ascontiguousarray(img)).resize((448, 448))
    q = (f"The robot must do this task: \"{m['instruction']}\". Which object must the robot grasp first? "
         "Answer only JSON: {\"object\": <name>, \"bbox_2d\": [x1, y1, x2, y2]}.")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=[im], return_tensors="pt").to(dev)
    with torch.no_grad():
        o = model.generate(**x, max_new_tokens=60, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", ans.split("bbox_2d")[-1])[:4]] if "bbox_2d" in ans else []
    gr, gc = m["pix_rowcol"]["obj"]; gr = H - 1 - gr   # 正解(生の画像の行・列)
    hit = None; dist = None
    if len(nums) == 4:
        x1, y1, x2, y2 = [v / 1000 * W for v in nums]   # Qwen3 系は 0〜1000 の相対座標
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if ORI == "rot180":
            cx, cy = W - 1 - cx, H - 1 - cy; x1, x2, y1, y2 = W - 1 - x2, W - 1 - x1, H - 1 - y2, H - 1 - y1
        dist = float(np.hypot(cx - gc, cy - gr)); hit = bool(x1 - 4 <= gc <= x2 + 4 and y1 - 4 <= gr <= y2 + 4)
    res.append({"task": m["task"], "ep": m["ep"], "obj": m["obj_name"], "ans": ans, "dist": dist, "hit": hit})
ok = [r for r in res if r["dist"] is not None]
d = sorted(r["dist"] for r in ok)
print(f"{M}{' +LoRA' if AD else ''} {ORI}: {len(res)} 枚・答えの形 {len(ok)}・枠に入った {sum(r['hit'] for r in ok)}・中心の距離 中央 {d[len(d) // 2] if d else -1:.1f}px・"
      f"10px 以内 {sum(x <= 10 for x in d)}・{(time.time() - t0) / len(res):.1f} 秒/枚")
json.dump(res, open(f"work/t3lite/ground_{M.split('/')[-1]}_{ORI}{'_ft' if AD else ''}.json", "w"), ensure_ascii=False, indent=1)
