"""★ 11/14 固定物だけの逆転: Qwen(+LoRA)の答え(触れる部位の名前・A・B)を本当の点と比べる。
   usage: python fx_qeval.py <LoRA の dir> [--gt work/t3lite/gt_fx_r] [--out x.json]   終わりの印 FX_QEVAL_DONE"""
import glob, json, re, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
B = "Qwen/Qwen3.5-0.8B"; AD = sys.argv[1]; GT = arg("--gt", "work/t3lite/gt_fx_r"); dev = "mps"
proc = AutoProcessor.from_pretrained(B); model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(B, dtype=torch.float16), AD).merge_and_unload().to(dev).eval()
CAMS = json.load(open("work/t3lite/see_cams.json")); res = []; t0 = time.time()
for f in sorted(glob.glob(GT + "/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
    q = (f"The robot must do this task: \"{m['instruction']}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=[im], return_tensors="pt").to(dev)
    with torch.no_grad(): o = model.generate(**x, max_new_tokens=60, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    CM = np.array(CAMS[re.search(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)", m["task"]).group(1)])
    def pt(key):
        mm = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
        if not mm: return None
        c_, r_, z_ = [float(mm.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
        A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); bb = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
        return np.r_[np.linalg.solve(A, bb), z_]
    a, b = pt("pick"), pt("place"); ta, tb = np.array(m["world"]["obj"]), np.array(m["world"]["tgt"]); nm = re.search(r'"object"\s*:\s*"([^"]*)"', ans)
    r = {"task": m["task"], "ep": m["ep"], "name": nm.group(1) if nm else None, "name_ok": bool(nm) and nm.group(1) == m["obj_name"].replace("_", " "), "raw": ans}
    if a is not None: r.update(a=a.tolist(), da=(a - ta).tolist())
    if a is not None and b is not None:
        v, tv = (b - a)[:2], (tb - ta)[:2]; r.update(b=b.tolist(), db=(b - tb).tolist(), dang=float(np.degrees(np.arccos(np.clip(v @ tv / (np.linalg.norm(v) * np.linalg.norm(tv) + 1e-9), -1, 1)))))
    res.append(r)
json.dump(res, open(arg("--out", "work/t3lite/fx_qeval.json"), "w"), ensure_ascii=False, indent=1)
for t in sorted({r["task"] for r in res}):
    R = [r for r in res if r["task"] == t]; da = np.array([r["da"] for r in R if "da" in r]) * 1000; db = np.array([r["db"] for r in R if "db" in r]) * 1000
    print(f"{t[2:40]:38s} n {len(R)} 名前 {sum(r['name_ok'] for r in R)} A 水平 中央 {np.median(np.linalg.norm(da[:, :2], axis=1)):.1f}mm 最大 {np.linalg.norm(da[:, :2], axis=1).max():.1f} 高さ 最大 {np.abs(da[:, 2]).max():.1f} | B 水平 中央 {np.median(np.linalg.norm(db[:, :2], axis=1)):.1f}mm 向き 最大 {max(r.get('dang', 999) for r in R):.1f}°", flush=True)
da = np.array([r["da"] for r in res if "da" in r]) * 1000; h = np.linalg.norm(da[:, :2], axis=1)
print(f"全体 n {len(res)} 名前 {sum(r['name_ok'] for r in res)} A 水平 中央 {np.median(h):.1f}mm 5mm 以内 {(h <= 5).sum()} 1cm 以内 {(h <= 10).sum()} 高さ 中央 {np.median(np.abs(da[:, 2])):.1f}mm  {(time.time() - t0) / len(res):.1f} 秒/枚")
print("FX_QEVAL_DONE", flush=True)
