"""★ 11/04 v2 掴む位置と置く位置の 2 点。位置当ての比べ(ユーザーの指示): u40 の最初の画面(work/t3lite/gt_u40、正解は sim の投影)で、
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
GT = sys.argv[sys.argv.index("--gt") + 1] if "--gt" in sys.argv else "work/t3lite/gt_u40"
fs = sorted(glob.glob(GT + "/*.npz")); fs = fs[:LIM] if LIM else fs
res = []; t0 = time.time()
for f in fs:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    img = raw[::-1, ::-1] if ORI == "rot180" else raw
    im = Image.fromarray(np.ascontiguousarray(img)).resize((448, 448))
    q = (f"The robot must do this task: \"{m['instruction']}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON: {\"object\": <name>, \"pick\": [x, y], \"place\": [x, y] or null}.")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=[im], return_tensors="pt").to(dev)
    with torch.no_grad():
        o = model.generate(**x, max_new_tokens=60, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    def pt_of(key):   # 180° 回した画像の x, y(0〜1000)→ 生の行・列
        mm = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
        if not mm: return None
        x, y = float(mm.group(1)) / 1000 * W, float(mm.group(2)) / 1000 * H
        return (H - 1 - y, W - 1 - x) if ORI == "rot180" else (y, x)
    def dist(key, gk):
        p = pt_of(key)
        if p is None or gk not in m["pix_rowcol"]: return None
        r, c = m["pix_rowcol"][gk]; r = H - 1 - r
        return float(np.hypot(p[0] - r, p[1] - c))
    dist_pick, dist_place = dist("pick", "obj"), dist("place", "tgt")
    res.append({"task": m["task"], "ep": m["ep"], "obj": m["obj_name"], "ans": ans, "pick": dist_pick, "place": dist_place, "has_place": "tgt" in m["pix_rowcol"]})
for k in ("pick", "place"):
    d = sorted(r[k] for r in res if r[k] is not None); n_need = sum(1 for r in res if k == "pick" or r["has_place"])
    print(f"{M}{' +LoRA' if AD else ''} {ORI} {GT.split('/')[-1]} {k}: 答え {len(d)}/{n_need}・距離 中央 {d[len(d) // 2] if d else -1:.1f}px・10px 以内 {sum(x <= 10 for x in d)}・20px 以内 {sum(x <= 20 for x in d)}")
print(f"  {(time.time() - t0) / len(res):.1f} 秒/枚")
json.dump(res, open(f"work/t3lite/ground2_{M.split('/')[-1]}_{ORI}{'_ft' if AD else ''}_{GT.split('/')[-1]}.json", "w"), ensure_ascii=False, indent=1)
