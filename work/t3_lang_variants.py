#!/usr/bin/env python3
"""10/08 出題予測「目印を変えた言い換え」(ユーザーの指示)。T3 の手本の行動・画像はそのまま、指示文だけ差し替えた写しを作る(sim 不要)。
A 型: "take X off/out of Y and {put it back|place it|put it} on the table {目印の句}" の目印を、最寄り以外の物体も含めて選び直す(公式例題も
  "behind the other two mugs" など最寄りでない目印を使う)。目印なしの形も混ぜる。
E 型: "take X off Y and put it on Z" → "move X from Y to Z" / "pick up X from Y and place it on Z"。
    python work/t3_lang_variants.py --pools work/pool_t3x2 work/pool_t3b --out work/pool_t3lang --per 1
"""
import argparse, glob, json, os, random, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from gen_reverse_bddl import article, region_centers, _SEC, _ON  # noqa: E402

TAILS = ["put it back on the table", "place it on the table", "put it on the table"]


def landmark_phrases(text, goal_region, obj):
    cen = region_centers(text)
    if goal_region not in cen:
        return []
    gx, gy = cen[goal_region]; mi = _SEC["init"].search(text); out = []
    for a_, b_ in _ON.findall(mi.group(1)) if mi else []:
        if a_ == obj or b_ not in cen or article(a_) == article(obj):
            continue
        cx, cy = cen[b_]; d = ((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5
        if d > 0.35:
            continue                      # 遠すぎる目印は使わない
        if d < 0.06:
            out.append(f"next to {article(a_)}"); continue
        dx, dy = gx - cx, gy - cy
        out.append(f"{'in front of' if dx > 0 else 'behind'} {article(a_)}" if abs(dx) >= abs(dy)
                   else f"to the {'right' if dy > 0 else 'left'} of {article(a_)}")
    return list(dict.fromkeys(out))


def variants(task, lang, text):
    if task[0] == "A":
        m = re.match(r"(take .+? (?:off|out of) .+?) and (?:put it back|place it|put it) on the table(.*)$", lang)
        g = re.search(r"\(:goal\s*\(And\s*\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", text)
        if not m or not g:
            return []
        head, cur = m.group(1), m.group(2).strip()
        sps = [s for s in landmark_phrases(text, g.group(2), g.group(1)) if s != cur] + [""]
        return [f"{head} and {t} {s}".strip() for s in sps for t in TAILS]
    if task[0] == "E":
        m = re.match(r"take (.+?) (off|out of) (.+?) and put it (on|in) (.+)$", lang)
        if not m:
            return []
        x, _, y, prep, z = m.groups()
        return [f"move {x} from {y} to {z}", f"pick up {x} from {y} and place it {prep} {z}", f"take {x} from {y} and put it {prep} {z}"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=1, help="1 本あたりの言い換えの数")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); n = 0; skip = 0
    texts = {}
    for d in ("work/t3_train", "work/t3_bench"):
        for p in (R / d).glob("*.bddl"):
            texts.setdefault(p.stem, p.read_text())
    for pool in a.pools:
        for f in sorted(glob.glob(f"{pool}/*.npz")):
            z = np.load(f); m = json.loads(str(z["meta"])); task = m["task_id"]; lang = m["instruction"]
            vs = [v for v in variants(task, lang, texts.get(task, "")) if v != lang]
            if not vs:
                skip += 1; continue
            rng = random.Random(f)
            for k, v in enumerate(rng.sample(vs, min(a.per, len(vs)))):
                m2 = dict(m, instruction=v, lang_variant=True, lang_orig=lang)
                arrs = {kk: z[kk] for kk in z.files if kk != "meta"}
                np.savez_compressed(out / f"{Path(pool).name}__{Path(f).stem}__L{k}.npz", meta=json.dumps(m2, ensure_ascii=False), **arrs)
                n += 1
    print(f"言い換え {n} 本(言い換えを作れない {skip} 本は飛ばした)→ {out}")


if __name__ == "__main__":
    main()
