"""★ 11/21 qv8.py = pod7/qv7.py の写し(什器の点の読み手の机上の物差し)。画ごとの本当のカメラ cm で答えを world に戻し、触れる点 A の水平の誤差(1cm・2cm 以内の割合)と、向かう向き A→B の誤差を出す。
   usage: python qv8.py <モデル> <LoRA の dir か ''> <出力 json> <画の dir> [<画の dir> ...]   env QV_N   印 QV8_DONE"""
import glob, json, os, re, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
B, AD, OUT, DS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
dev = "cuda" if torch.cuda.is_available() else "mps"; proc = AutoProcessor.from_pretrained(B)
mdl = AutoModelForImageTextToText.from_pretrained(B, dtype=torch.float32)
if AD:
    from peft import PeftModel
    mdl = PeftModel.from_pretrained(mdl, AD).merge_and_unload()
mdl = mdl.to(dev).eval(); N = int(os.environ.get("QV_N", 0))
CAMS = {k: np.array(v) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cams.json"))).items()}   # 素のカメラ(部屋ごと)。cm の無い画(摂動なしの gt_u40)は課題名の部屋で引く


def ask(raw, ins):
    H, W = raw.shape[:2]
    q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
    def gen(t, n):
        x = proc(text=[t], images=[im], return_tensors="pt").to(dev)
        with torch.no_grad(): o = mdl.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
        return proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    ans = gen(txt, 60)
    if re.search(r'"place"\s*:\s*null', ans):
        head = ans[:re.search(r'"place"\s*:', ans).end()] + " ["; ans = head + gen(txt + head, 24)
    return ans


def d3(key, ans, CM, H, W):
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
    if not m: return None, None
    c_, r_, z_ = [float(m.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
    A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
    try: return np.r_[np.linalg.solve(A, b), z_], (v, u)
    except np.linalg.LinAlgError: return None, None


ROWS = []; t0 = time.time()
for D in DS:
    FS = sorted(glob.glob(D + "/*.npz")); FS = FS[::max(1, len(FS) // N)][:N] if N else FS; R = []
    for f in FS:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = np.asarray(z["image"], np.uint8); H, W = raw.shape[:2]; w = m["world"]; P_ = m["pix_rowcol"]
        if "obj" not in w or not m.get("obj_name"): continue
        CM = np.asarray(z["cm"], np.float64) if "cm" in z.files else CAMS[[k for k in ("KITCHEN", "LIVING_ROOM", "STUDY") if k in m["task"]][0]]; ans = ask(raw, m["instruction"]); pk, pkp = d3("pick", ans, CM, H, W); pl, plp = d3("place", ans, CM, H, W)
        a = 99. if pk is None else float(np.linalg.norm((pk - np.asarray(w["obj"]))[:2])) * 100
        b = None if "tgt" not in w else 99. if pl is None else float(np.linalg.norm((pl - np.asarray(w["tgt"]))[:2])) * 100
        apx = None if pkp is None else float(np.hypot(pkp[0] - P_["obj"][0], pkp[1] - P_["obj"][1])); bpx = None if (plp is None or "tgt" not in P_) else float(np.hypot(plp[0] - P_["tgt"][0], plp[1] - P_["tgt"][1]))
        tin = "tgt" in P_ and 0 <= P_["tgt"][0] < H and 0 <= P_["tgt"][1] < W and m.get("pix_depth", {}).get("tgt", 1.0) > 0
        ang = None
        if pk is not None and pl is not None and "tgt" in w:
            v1 = (pl - pk)[:2]; v2 = (np.asarray(w["tgt"]) - np.asarray(w["obj"]))[:2]; n_ = np.linalg.norm(v1) * np.linalg.norm(v2)
            ang = float(np.degrees(np.arccos(np.clip(v1 @ v2 / n_, -1, 1)))) if n_ > 1e-9 else None
        R.append(dict(d=D.rstrip("/").split("/")[-1], f=os.path.basename(f), task=m["task"], cond=m.get("cond", ""), view=m.get("view"), ans=ans, a=a, b=b, apx=apx, bpx=bpx, tin=bool(tin), ang=ang, noise=m.get("noise"), mode=m.get("mode"), vis=m.get("vis")))
    E1 = np.array([r["a"] for r in R]); E2 = np.array([r["b"] for r in R if r["b"] is not None]); E3 = np.array([r["b"] for r in R if r["b"] is not None and r["tin"]])
    f3 = lambda E: f"n {len(E)} 中央 {np.median(E):.2f}cm 1cm 以内 {(E < 1).mean():.2f} 2cm 以内 {(E < 2).mean():.2f} 3cm 以内 {(E < 3).mean():.2f} 6cm 超 {(E > 6).mean():.2f} 20cm 超 {(E > 20).mean():.2f}" if len(E) else "n 0"
    G = np.array([r["ang"] for r in R if r["ang"] is not None]); gm = float(np.median(G)) if len(G) else float("nan"); g15 = float((G > 15).mean()) if len(G) else float("nan")
    print(f"{D.rstrip('/').split('/')[-1]}: 触れる点 A {f3(E1)} | 向き(A→B) n {len(G)} 中央 {gm:.1f}° 15° 超 {g15:.2f} | {time.time() - t0:.0f}秒", flush=True); ROWS += R
json.dump(ROWS, open(OUT, "w")); print("QV8_DONE", OUT, len(ROWS))
