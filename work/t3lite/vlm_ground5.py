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
res = []; t0 = time.time(); CAMS = json.load(open("work/t3lite/see_cams.json"))
for f in fs:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    img = raw[::-1, ::-1] if ORI == "rot180" else raw
    im = Image.fromarray(np.ascontiguousarray(img)).resize((448, 448))
    q = (f"The robot must do this task: \"{m['instruction']}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=[im], return_tensors="pt").to(dev)
    with torch.no_grad():
        o = model.generate(**x, max_new_tokens=60, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    if "--force-place" in sys.argv and re.search(r'"place"\s*:\s*null', ans):   # ★ 11/07 学習の正解に無かった課題で null を返す → 答えの出だしを与えて必ず座標を言わせる
        head = ans[:re.search(r'"place"\s*:', ans).end()] + " ["; x2 = proc(text=[text + head], images=[im], return_tensors="pt").to(dev)
        with torch.no_grad(): o2 = model.generate(**x2, max_new_tokens=24, do_sample=False)
        ans = head + proc.batch_decode(o2[:, x2["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    sc = re.sub(r"^[A-E]_", "", re.search(r"([A-Z_]+_SCENE\d+)", m["task"]).group(1)); CM = np.array(CAMS[sc]); world = {}
    def d3(key, gk):
        mm = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
        if not mm: return None, None
        c_, r_, z_ = [float(mm.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
        A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); bb = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
        p = np.r_[np.linalg.solve(A, bb), z_]; world[key] = [float(q) * 1000 for q in p]
        if gk not in m["world"]: return None, None
        t = np.array(m["world"][gk]); return float(np.linalg.norm(p - t)) * 100, float(np.linalg.norm((p - t)[:2])) * 100
    dist_pick, xy_pick = d3("pick", "obj"); dist_place, xy_place = d3("place", "tgt")
    res.append({"task": m["task"], "ep": m["ep"], "obj": m["obj_name"], "ans": json.dumps(world), "raw": ans, "pick": dist_pick, "place": dist_place, "pick_xy": xy_pick, "place_xy": xy_place, "has_place": "tgt" in m["pix_rowcol"]})
for k in ("pick", "place"):
    d = sorted(r[k] for r in res if r[k] is not None); xy = sorted(r[k + "_xy"] for r in res if r[k + "_xy"] is not None); n_need = sum(1 for r in res if k == "pick" or r["has_place"])
    print(f"{M}{' +LoRA' if AD else ''} {GT.split('/')[-1]} {k}: 答え {len(d)}/{n_need}・3 次元の誤差 中央 {d[len(d) // 2] if d else -1:.1f}cm・水平 中央 {xy[len(xy) // 2] if xy else -1:.1f}cm・水平 2.5cm 以内 {sum(x <= 2.5 for x in xy)}・5cm 以内 {sum(x <= 5 for x in xy)}")
print(f"  {(time.time() - t0) / len(res):.1f} 秒/枚")
json.dump(res, open(f"work/t3lite/ground5_{M.split('/')[-1]}_{ORI}{'_ft' if AD else ''}_{GT.split('/')[-1]}.json", "w"), ensure_ascii=False, indent=1)
