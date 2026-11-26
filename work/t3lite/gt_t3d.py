#!/usr/bin/env python3
"""★ 11/09 gt_t3d: プールの T3 向きの手本(指示文が take/remove/lift で始まる u55 印、約 2,100 本)を gt_pool と同じ作り方で Qwen の例へ(最初のコマ・掴む/置くはそのまま)。
   ユーザー方針。u40 の評価 init と画面が同じものは外す(最初の物の位置が評価 init と 1cm 以内)。以下は gt_pool の説明。★ 11/07 全プールの後付けラベルを Qwen の学習の形(gt_train と同じ npz)へ。u55 の課題は入れない。掴む位置 = 指が閉じ始めた手先 − 2cm、置く位置 = 離した手先 − 8cm。カメラの摂動なしだけ、カメラ行列は場面名から(学習時のラベル作りだけ)。
   usage: gt_pool.py --out work/t3lite/gt_pool --n 8000 --per 10"""
import argparse, json, os, random, re, sys, collections, glob
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "oft_gpu"); from t3lite import _frames
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--per", type=int, default=10); a = ap.parse_args()
CAM = json.load(open("work/t3lite/see_cams.json"))
def name(ins):
    m = re.search(r"\b(?:put|pick up|take|place|move|grab|stack|pick) (?:both )?(?:the )?(.+?) (?:on|in|into|to|off|out|at|and|from|behind|onto|inside|under|next|back)\b", ins); return m.group(1) if m else "handle"
from PIL import Image
EV = []
for f_ in glob.glob("work/t3lite/gt_u40/*.npz"):
    EV.append(np.asarray(Image.fromarray(np.ascontiguousarray(np.load(f_, allow_pickle=True)["image"])).resize((32, 32)), float))
def pix(M, p):
    X = np.r_[p, 1.0]; w = M[2] @ X; return [float(M[1] @ X / w), float(M[0] @ X / w)]
def work(r):
    try:
        z = np.load(r["file"], allow_pickle=True); k = r["ep"]; im = _frames(z[f"front_{k}"], [0])[0]; st0 = z[f"state_{k}"][0]
        m0 = json.loads(str(z["meta"])); tid = str(m0.get("task_id", "")); vw = re.search(r"view_([-\d_]+?)_(?:initstate|noise|$)", tid)
        if (vw and not vw.group(1).startswith("0_0_100_0_0")) or "amera" in str(m0.get("category")) or "camera" in str(m0.get("vis")).lower() or (re.search(r"v\d+_\d+_\d+_\d+_\d+", str(m0.get("vis"))) and "v0_0_100_0_0" not in str(m0.get("vis"))): return None
        ig = np.asarray(im, float).mean(2)
        sm = np.asarray(Image.fromarray(np.asarray(im, np.uint8)).resize((32, 32)), float)
        if any(np.abs(sm - g_).mean() < 8 for g_ in EV): return "SAME"   # ★ u40 の評価 init と同じ画面は学習に入れない
        if np.abs(np.diff(ig, axis=0)).mean() + np.abs(np.diff(ig, axis=1)).mean() < 9: return None   # ★ ぼかし・極端な摂動の画面は点の学習に使わない
        if st0[7] < .012: return None   # 最初から指が閉じている = 把持の途中から
        sc = re.search(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)", os.path.basename(r["file"])).group(1); M = np.array(CAM[sc]); pk = np.array(r["pick"]) - [0, 0, .02]; pl = None if r["place"] is None else np.array(r["place"]) - [0, 0, .08]; P = {"obj": pix(M, pk)}
        if not (3 <= P["obj"][0] <= 124 and 3 <= P["obj"][1] <= 124): return None
        W = {"obj": pk.tolist()}
        if pl is not None:
            q = pix(M, pl)
            if 0 <= q[0] <= 127 and 0 <= q[1] <= 127: P["tgt"] = q; W["tgt"] = pl.tolist()
        fn = f"{a.out}/{abs(hash(r['file'])) % 10**12}_{k}.npz"; np.savez_compressed(fn, image=np.asarray(im, np.uint8), meta=json.dumps(dict(task=os.path.basename(r["file"]), ep=k, instruction=r["ins"], obj_name=name(r["ins"]), region="", pix_rowcol=P, world=W), ensure_ascii=False)); return fn
    except Exception as e: return "ERR " + type(e).__name__ + str(e)[:80]
if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True); R = [json.loads(l) for l in open("work/t3lite/pool_index.jsonl")]; rng = random.Random(0); s = [r for r in R if "pick" in r and r["u55"] and r["ins"].split()[:1] in (["take"], ["remove"], ["lift"]) and r["ins"] and re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+", os.path.basename(r["file"])) and "camera" not in r["file"] and r["i"] >= 10 and r["z_lift"] > .03]; g = collections.defaultdict(list)
    for r in s: g[(re.search(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)", os.path.basename(r["file"])).group(1), r["ins"])].append(r)
    print("使える", len(s), "場面×指示文", len(g)); pick = []
    for k, v in g.items(): rng.shuffle(v); pick += v[:a.per]
    rng.shuffle(pick); pick = pick[:int(a.n * 1.2)]; print("変換", len(pick), flush=True)
    with Pool(4) as p: res = p.map(work, pick, 16)
    print("同じ画面", sum(1 for x in res if x == "SAME"), "OK", sum(1 for x in res if x and x != "SAME" and not x.startswith("ERR")), "外し", sum(1 for x in res if x is None), "ERR", [x for x in res if x and x.startswith("ERR")][:3], "GT_T3D_DONE")
