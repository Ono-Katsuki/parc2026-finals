#!/usr/bin/env python3
"""★ 11/09 gt_rev: u55 の元の順方向の手本(プールの u55 印)を逆向きの例へ。画像は最後のコマ(順方向の終わり = 逆向きの始まり)、掴む = 離した手先 − 2cm、置く = 掴んだ手先 − 2cm、指示文は u55 の bddl。カメラの摂動なしだけ。
   以下は gt_pool の説明。★ 11/07 全プールの後付けラベルを Qwen の学習の形(gt_train と同じ npz)へ。u55 の課題は入れない。掴む位置 = 指が閉じ始めた手先 − 2cm、置く位置 = 離した手先 − 8cm。カメラの摂動なしだけ、カメラ行列は場面名から(学習時のラベル作りだけ)。
   usage: gt_pool.py --out work/t3lite/gt_pool --n 8000 --per 10"""
import argparse, json, os, random, re, sys, collections, glob
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "oft_gpu"); from t3lite import _frames
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--per", type=int, default=10); a = ap.parse_args()
CAM = json.load(open("work/t3lite/see_cams.json"))
def name(ins):
    m = re.search(r"\b(?:put|pick up|take|place|move|grab|stack|pick) (?:both )?(?:the )?(.+?) (?:on|in|into|to|off|out|at|and|from|behind|onto|inside|under|next|back)\b", ins); return m.group(1) if m else "handle"
def pix(M, p):
    X = np.r_[p, 1.0]; w = M[2] @ X; return [float(M[1] @ X / w), float(M[0] @ X / w)]
def work(r):
    try:
        z = np.load(r["file"], allow_pickle=True); k = r["ep"]; n_ = len(z[f"state_{k}"]); im = _frames(z[f"front_{k}"], [n_ - 1])[n_ - 1]; st0 = z[f"state_{k}"][0]
        m0 = json.loads(str(z["meta"])); tid = str(m0.get("task_id", "")); vw = re.search(r"view_([-\d_]+?)_(?:initstate|noise|$)", tid)
        if (vw and not vw.group(1).startswith("0_0_100_0_0")) or "amera" in str(m0.get("category")) or "camera" in str(m0.get("vis")).lower() or (re.search(r"v\d+_\d+_\d+_\d+_\d+", str(m0.get("vis"))) and "v0_0_100_0_0" not in str(m0.get("vis"))): return None
        ig = np.asarray(im, float).mean(2)
        if np.abs(np.diff(ig, axis=0)).mean() + np.abs(np.diff(ig, axis=1)).mean() < 9: return None   # ★ ぼかし・極端な摂動の画面は点の学習に使わない
        if st0[7] < .012: return None   # 最初から指が閉じている = 把持の途中から
        if r["place"] is None: return None
        sc = re.search(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)", os.path.basename(r["file"])).group(1); M = np.array(CAM[sc]); pk = np.array(r["place"]) - [0, 0, .02]; pl = np.array(r["pick"]) - [0, 0, .02]; P = {"obj": pix(M, pk)}
        if not (3 <= P["obj"][0] <= 124 and 3 <= P["obj"][1] <= 124): return None
        W = {"obj": pk.tolist()}
        if pl is not None:
            q = pix(M, pl)
            if 0 <= q[0] <= 127 and 0 <= q[1] <= 127: P["tgt"] = q; W["tgt"] = pl.tolist()
        fn = f"{a.out}/{abs(hash(r['file'])) % 10**12}_{k}.npz"; np.savez_compressed(fn, image=np.asarray(im, np.uint8), meta=json.dumps(dict(task=os.path.basename(r["file"]), ep=k, instruction=r["rev"], obj_name=name(r["rev"]), u55=r["u55task"], region="", pix_rowcol=P, world=W), ensure_ascii=False)); return fn
    except Exception as e: return "ERR " + type(e).__name__ + str(e)[:80]
if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True); B = json.load(open("work/t3_train/BENCH.json")); U = {}
    for p in glob.glob("work/t3_u55/*.bddl"):
        st = os.path.basename(p)[:-5]; src = B.get(st, {}).get("source", ""); m_ = re.search(r"\(:language\s+([^)]*)\)", open(p).read()); lang = B.get(st, {}).get("language") or (" ".join(m_.group(1).split()) if m_ else "")
        if not lang: continue
        if src: U.setdefault(src, []).append((st, lang))
    srcs = sorted(U, key=len, reverse=True); R = [json.loads(l) for l in open("work/t3lite/pool_index.jsonl")]; rng = random.Random(0); g = collections.defaultdict(list)
    for r in R:
        if not (r.get("u55") and r.get("pick") and r.get("place")): continue
        b = os.path.basename(r["file"]); m = next((s_ for s_ in srcs if b.startswith(s_) or ("_" + s_) in b), None)
        if not m: continue
        for st, lang in U[m]: g[st].append(dict(r, rev=lang, u55task=st))
    print("u55 課題", len(g), "例の候補", sum(map(len, g.values()))); pick = []
    for k, v in g.items(): rng.shuffle(v); pick += v[:a.per]
    rng.shuffle(pick); print("変換", len(pick), flush=True)
    with Pool(4) as p: res = p.map(work, pick, 16)
    print("OK", sum(1 for x in res if x and not x.startswith("ERR")), "外し", sum(1 for x in res if x is None), "ERR", [x for x in res if x and x.startswith("ERR")][:3], "GT_REV_DONE")
