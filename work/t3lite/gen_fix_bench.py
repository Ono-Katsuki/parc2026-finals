#!/usr/bin/env python3
"""★ 11/14 什器だけを動かす課題(引き出し・コンロ・電子レンジ)の逆転を作る。
種の libero_90/10 のうち goal が Open/Close/Turnon/Turnoff だけの課題を拾い、init と goal の述語を入れ替える。
work/gen_t3_bench.py は「置く(On/In)」の逆しか作らないので、この型は u40・gtrh に 1 本も無い。
    python work/t3lite/gen_fix_bench.py --out work/t3lite/fx_bddl
"""
import argparse, json, os, re
from pathlib import Path

SEED = Path(os.path.expanduser("~/dev/LIBERO-plus/libero/libero/bddl_files"))
INV = {"open": "Close", "close": "Open", "turnon": "Turnoff", "turnoff": "Turnon"}
PRED = re.compile(r"\((Open|Close|Turnon|Turnoff)\s+([A-Za-z0-9_]+)\s*\)", re.I)
WORD = [("open", "close"), ("turn on", "turn off")]

def flip_lang(s):
    out = []
    for part in s.split(" and "):
        for a, b in WORD:
            if part.startswith(a + " "): part = b + part[len(a):]; break
            if part.startswith(b + " "): part = a + part[len(b):]; break
        out.append(part)
    return " and ".join(out)

def gen(text):
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S); i = re.search(r"\(:init(.*?)\n\s*\)\s*\n", text, re.S)
    gp = PRED.findall(g.group(1))
    if not gp or re.search(r"\((On|In)\s", g.group(1)): return None
    init = i.group(1)
    for p, x in gp:   # 逆転: 順方向の goal の状態から始め、順方向の init の状態(無ければ反対)へ戻す
        init = re.sub(rf"\n\s*\((Open|Close|Turnon|Turnoff)\s+{x}\s*\)", "", init, flags=re.I)
        init = init.rstrip() + f"\n    ({p.capitalize()} {x})"
    goal = "\n    (And " + " ".join(f"({INV[p.lower()]} {x})" for p, x in gp) + ")"
    lang = re.search(r"\(:language\s+(.*?)\)", text).group(1).strip().lower()
    text = text[:i.start(1)] + init + text[i.end(1):]
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S); text = text[:g.start(1)] + goal + text[g.end(1):]
    text = re.sub(r"\(:language\s+.*?\)", f"(:language {flip_lang(lang)})", text, count=1)
    return text, flip_lang(lang), gp

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="work/t3lite/fx_bddl"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); meta = {}
    for suite in ("libero_90", "libero_10"):
        for f in sorted((SEED / suite).glob("*.bddl")):
            r = gen(f.read_text())
            if r is None: continue
            (out / f"F_{f.stem}.bddl").write_text(r[0]); meta[f"F_{f.stem}"] = dict(mechanism="F_fixture_only", source=f.stem, language=r[1], preds=r[2])
            print(f"F_{f.stem[:60]:60s} → {r[1]}")
    json.dump(meta, open(out / "BENCH.json", "w"), indent=1, ensure_ascii=False); print(len(meta), "本")
