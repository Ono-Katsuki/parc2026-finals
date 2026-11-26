#!/usr/bin/env python3
"""T3採取の**素材**を種類で数える。件数ではなく種類数を先に見るための道具。

監査(2026-09-01)で判明: 既存プールは 1,603ep の実体が 975本・素タスク27種で、
対象物の44.5%が akita_black_bowl、置き場の93%が plate+basket。
**公式T3の tray / shelf は0件**だった。同じ罠を三度踏まないために、
採取ソースを選ぶ前にこれを回す。
"""
from __future__ import annotations
import json, re, sys, collections
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
POOL = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "work/pool_pi05"
BDDL_ROOT = Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"

_STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                    r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                    r"|_noise_\d+$")
_ON = re.compile(r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)")
_SEC = {s: re.compile(rf"\(:{s}(.*?)\n(\s*)\)\s*\n", re.S) for s in ("init", "goal")}
_RE_REG = re.compile(
    r"\(([a-z0-9_]+)\s*\n\s*\(:target\s+(\w+)\)\s*\n\s*\(:ranges\s*\(\s*\n?\s*\(([-\d.eE ]+)\)", re.S)

_INDEX = None
def find_bddl(tid: str):
    global _INDEX
    if _INDEX is None:
        _INDEX = {p.stem: p for p in BDDL_ROOT.rglob("*.bddl")}
    return _INDEX.get(tid) or _INDEX.get(_STRIP.sub("", tid))


def holder_kind(name: str) -> str:
    n = name.lower()
    for k in ("tray", "basket", "shelf", "cabinet", "drawer", "plate", "bowl",
              "caddy", "stove", "rack", "pot"):
        if k in n:
            return k
    return "other"


def main() -> int:
    files = sorted(POOL.glob("*.npz"))
    print(f"ソース {len(files)} 本 ← {POOL}")
    rows = []
    n_nobddl = n_nogoal = 0
    for f in files:
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        bp = find_bddl(m["task_id"])
        if bp is None:
            n_nobddl += 1; continue
        text = bp.read_text()
        mg, mi = _SEC["goal"].search(text), _SEC["init"].search(text)
        if not mg or not mi:
            n_nogoal += 1; continue
        # goal の (On/In X Y) で Y が「物体」= T3化できる組
        objs = set(re.findall(r"^\s+([a-z0-9_]+)\s*$", 
                              re.search(r"\(:objects(.*?)\n\s*\)\s*\n", text, re.S).group(1), re.M)) \
               if re.search(r"\(:objects(.*?)\n\s*\)\s*\n", text, re.S) else set()
        g = [(a, b) for a, b in _ON.findall(mg.group(1)) if b in objs or "region" not in b]
        if not g:
            n_nogoal += 1; continue
        obj, holder = g[0]
        home = next((b for a, b in _ON.findall(mi.group(1)) if a == obj), "")
        half = None
        for nm, tgt, rng in _RE_REG.findall(text):
            if home in (nm, f"{tgt}_{nm}"):
                v = [float(x) for x in rng.split()]
                if len(v) == 4:
                    half = (abs(v[2]-v[0])/2, abs(v[3]-v[1])/2)
                break
        rows.append({"file": f.name, "task": _STRIP.sub("", m["task_id"]),
                     "scene": m["task_id"].split("_SCENE")[0],
                     "obj": re.sub(r"_\d+$", "", obj), "holder": re.sub(r"_\d+$", "", holder),
                     "kind": holder_kind(holder), "home": home,
                     "half": half, "cat": m.get("category", "")})
    print(f"  bddl未解決 {n_nobddl} / goalが領域のみ(=T3化不可) {n_nogoal} → 採取候補 {len(rows)}")

    def tab(key, top=14):
        c = collections.Counter(r[key] for r in rows)
        print(f"\n--- {key}: {len(c)} 種 ---")
        for k, v in c.most_common(top):
            print(f"  {v:5d}  {k}")
        if len(c) > top:
            print(f"  … 他 {len(c)-top} 種")
    for k in ("kind", "holder", "obj", "scene", "task"):
        tab(k)

    print("\n--- ゴール領域の半幅(cm) ---")
    hs = [r["half"] for r in rows if r["half"]]
    if hs:
        import statistics as st
        xs = sorted(h[0]*100 for h in hs)
        print(f"  取得できた {len(hs)}/{len(rows)}  中央値 {st.median(xs):.1f}cm  "
              f"最小 {xs[0]:.1f}  最大 {xs[-1]:.1f}")
        print(f"  公式T3は 7.0〜11.5cm。半幅{st.median(xs):.1f}cm は公式の "
              f"{(st.median(xs)/7.0):.2f}倍")
    json.dump(rows, open(R / "work/evalcfg/t3_source_survey.json", "w"), indent=1)
    print(f"\n→ work/evalcfg/t3_source_survey.json に {len(rows)} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
