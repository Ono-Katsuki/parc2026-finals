"""★ 11/07 Qwen の重みを直接書き換える試し(ユーザーの指示・論文 Weight-Space Programming の形)。
   的: 置く位置の水平誤差(u40 で 5.9cm)。ずれは一様な偏りでなく課題ごとの目印違い(倍率合わせは学習外の半分で悪化)。
   方向: 探索側の例で「正解の答えを読ませたとき」と「自分の答えを読ませたとき」の各層 MLP 出力(down_proj)の差を place の字句で平均。
   編集: W ← W + α v vᵀ W(その層が残差へ書く成分のうち v 方向だけを α 倍強める/弱める)。重みだけの変更。
   探索は u40 の課題の半分(並べた課題の偶数番)、試験は残り半分で 1 回だけ。周ごとに方向を取り直す(論文は 50 周で効いた)。
   usage: python qwen_edit.py [--rounds 3] [--layers 4,8,12,15,19,22] [--alphas 1,3,-1] [--out work/t3lite/qedit]"""
import argparse, glob, json, re, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--layers", default="4,8,12,15,19,22"); ap.add_argument("--alphas", default="1,3,-1")
ap.add_argument("--adapter", default="work/t3lite/ft7_q08"); ap.add_argument("--out", default="work/t3lite/qedit")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
dev = "mps"; M = "Qwen/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float16).to(dev).eval()
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
DP = {int(re.search(r"layers\.(\d+)\.", n).group(1)): m for n, m in model.named_modules() if re.search(r"language_model\.layers\.\d+\.mlp\.down_proj$", n)}
assert len(DP) == 24, len(DP)
CAMS = json.load(open("work/t3lite/see_cams.json"))


def name_of(o): return re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def question(ins):   # vlm_ground5.py と同じ
    return (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
            "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")


EX = []
for f in sorted(glob.glob("work/t3lite/gt_u40/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    Wd, P = m["world"], m["pix_rowcol"]; rc = lambda k: [round((W - 1 - P[k][1]) / W * 1000), round(P[k][0] / H * 1000), round(float(Wd[k][2]) * 1000)]
    gt = json.dumps({"object": name_of(m["obj_name"]), "pick": rc("obj"), "place": rc("tgt") if "tgt" in Wd and "tgt" in P else None})
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
    txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question(m["instruction"])}]}], add_generation_prompt=True, enable_thinking=False)
    sc = re.sub(r"^[A-E]_", "", re.search(r"([A-Z_]+_SCENE\d+)", m["task"]).group(1))
    EX.append(dict(task=m["task"], ep=m["ep"], im=im, txt=txt, gt=gt, world=Wd, W=W, H=H, CM=np.array(CAMS[sc])))
tasks = sorted(set(e["task"] for e in EX)); half = {t: i % 2 for i, t in enumerate(tasks)}
SEARCH = [e for e in EX if half[e["task"]] == 0]; TEST = [e for e in EX if half[e["task"]] == 1]


def gen(e):
    x = proc(text=[e["txt"]], images=[e["im"]], return_tensors="pt").to(dev)
    with torch.no_grad(): o = model.generate(**x, max_new_tokens=60, do_sample=False)
    ans = proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    if re.search(r'"place"\s*:\s*null', ans):   # vlm_ground5 --force-place と同じ
        head = ans[:re.search(r'"place"\s*:', ans).end()] + " ["; x2 = proc(text=[e["txt"] + head], images=[e["im"]], return_tensors="pt").to(dev)
        with torch.no_grad(): o2 = model.generate(**x2, max_new_tokens=24, do_sample=False)
        ans = head + proc.batch_decode(o2[:, x2["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return ans


def err(e, ans, key, gk):
    mm = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
    if gk not in e["world"]: return None
    if not mm: return 30.0
    W, H, CM = e["W"], e["H"], e["CM"]; c_, r_, z_ = [float(mm.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
    A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); bb = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
    try: p = np.linalg.solve(A, bb)
    except np.linalg.LinAlgError: return 30.0
    return float(np.linalg.norm(p - np.array(e["world"][gk][:2]))) * 100


def score(S):
    ans = [gen(e) for e in S]
    pl = [err(e, s, "place", "tgt") for e, s in zip(S, ans)]; pk = [err(e, s, "pick", "obj") for e, s in zip(S, ans)]
    pl = [x for x in pl if x is not None]; pk = [x for x in pk if x is not None]
    r = dict(place_med=float(np.median(pl)), place_5=int(sum(x <= 5 for x in pl)), place_clip=float(np.mean(np.minimum(pl, 20))), n_place=len(pl),
             pick_med=float(np.median(pk)), pick_5=int(sum(x <= 5 for x in pk)), pick_clip=float(np.mean(np.minimum(pk, 20))))
    return r, ans


def mlp_outs(e, ans):   # place 以降の答えの字句で各層の down_proj 出力の平均
    k = re.search(r'"place"\s*:\s*\[', ans)
    if not k: return None
    n_pre = proc(text=[e["txt"] + ans[:k.end()]], images=[e["im"]], return_tensors="pt")["input_ids"].shape[1]
    x = proc(text=[e["txt"] + ans + "<|im_end|>"], images=[e["im"]], return_tensors="pt").to(dev); n = x["input_ids"].shape[1]
    acc = {}; hs = [DP[L].register_forward_hook(lambda mod, i, o, L=L: acc.__setitem__(L, o[0, n_pre - 1:n - 2].float().mean(0).cpu())) for L in DP]
    with torch.no_grad(): model(**x)
    for h in hs: h.remove()
    return acc


def directions(ans):
    D = {L: torch.zeros(1024) for L in DP}; c = 0
    for e, s in zip(SEARCH, ans):
        if json.loads(e["gt"])["place"] is None: continue
        g, m_ = mlp_outs(e, e["gt"]), mlp_outs(e, s)
        if g is None or m_ is None: continue
        for L in DP: D[L] += g[L] - m_[L]
        c += 1
    return {L: D[L] / D[L].norm() for L in DP}, c


def apply(L, v, al):   # W ← W + α v vᵀ W
    Wt = DP[L].weight.data; vv = v.to(dev, Wt.dtype)
    delta = al * torch.outer(vv, vv @ Wt); Wt += delta; return delta


log = open(OUT / "log.jsonl", "a"); t0 = time.time()
def say(**k): print(json.dumps(k, ensure_ascii=False), flush=True); log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush()
base, ans = score(SEARCH); say(stage="base_search", **base, sec=round(time.time() - t0))
cur = base; applied = []; ORIG = {}
for rd in range(a.rounds):
    dirs, c = directions(ans); say(stage="dirs", round=rd, n=c)
    best = None
    for L in map(int, a.layers.split(",")):
        for al in map(float, a.alphas.split(",")):
            d = apply(L, dirs[L], al); r, an = score(SEARCH); DP[L].weight.data -= d
            say(stage="try", round=rd, layer=L, alpha=al, **r, sec=round(time.time() - t0))
            ok = r["place_clip"] < cur["place_clip"] - 0.05 and r["pick_clip"] <= cur["pick_clip"] + 0.2   # 掴む位置を悪くしない
            if ok and (best is None or r["place_clip"] < best[0]["place_clip"]): best = (r, an, L, al)
    if best is None: say(stage="no_gain", round=rd); break
    r, ans, L, al = best; ORIG.setdefault(L, DP[L].weight.data.clone()); apply(L, dirs[L], al); torch.save({"v": dirs[L], "alpha": al}, OUT / f"edit_r{rd}_L{L}.pt"); applied.append((rd, L, al)); cur = r
    say(stage="adopt", round=rd, layer=L, alpha=al, **r)
tr, _ = score(TEST); say(stage="test_edited", applied=applied, **tr, sec=round(time.time() - t0))
for L, w0 in ORIG.items(): DP[L].weight.data.copy_(w0)   # 元に戻して試験側の基準
tb, _ = score(TEST); say(stage="test_base", **tb, sec=round(time.time() - t0))
print("QEDIT_DONE", flush=True)
