#!/usr/bin/env python3
"""摂動の組み合わせ(照明 or 背景 × カメラ × ノイズ × RIS)の変種 id を作る(2026-09-30)。

ユーザーの指示。配布パイプラインの設定には
enable_composition(組み合わせ)があり、新 T3「既知タスク・未知ドメイン」の候補でもあるが、手持ちのデータは
単一カテゴリの変種だけだった。
名前の作り: <照明/背景の bddl 名>_view_<h_v_s_r_e>_initstate_<N>[_noise_<M>]。env_wrapper は _view_ で切って
前半を bddl(照明/背景の変種ファイルは実在)、後半をカメラ・RIS・ノイズとして解釈する(09/30 に作れることを確認)。
値はどれも同じ基タスクの既存の単一カテゴリ変種から借りる(実在する組だけ)。

    ./venv/bin/python work/make_combo_variants.py --tc work/evalcfg/tc_l90.json --out work/evalcfg/tc_l90_combo.json --per-base 4
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_fast import base_of_name  # noqa: E402

VIEW = re.compile(r"_view_(\d+_\d+_\d+_\d+_\d+)_initstate_(\d+)(?:_noise_(\d+))?$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-base", type=int, default=4, help="基タスクあたりの組み合わせ変種の数")
    ap.add_argument("--exclude", action="append", default=[], help="物差しの id(これを含む組は作らない)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    tc = json.load(open(a.tc))
    out = {}
    for suite, L in tc.items():
        by = {}
        for t in L:
            if t["name"] in excl:
                continue
            b = base_of_name(t["name"]); d = by.setdefault(b, {"scene": [], "cam": [], "noise": [], "ris": []})
            m = VIEW.search(t["name"])
            if t["category"] in ("Light Conditions", "Background Textures") and not m:
                d["scene"].append(t["name"])
            elif m and t["category"] == "Camera Viewpoints" and m.group(2) == "0" and not m.group(3):
                d["cam"].append(m.group(1))
            elif m and t["category"] == "Sensor Noise" and m.group(3):
                d["noise"].append(m.group(3))
            elif m and t["category"] == "Robot Initial States" and m.group(2) != "0":
                d["ris"].append(m.group(2))
        res = []
        for b, d in sorted(by.items()):
            if not d["scene"] or not d["cam"]:
                continue
            seen = set()
            for _ in range(a.per_base * 5):
                if len([x for x in res if x["base"] == b]) >= a.per_base:
                    break
                scene = rng.choice(d["scene"]); cam = rng.choice(d["cam"])
                ris = rng.choice(d["ris"]) if d["ris"] and rng.random() < 0.5 else "0"
                noise = rng.choice(d["noise"]) if d["noise"] and rng.random() < 0.5 else None
                name = f"{scene}_view_{cam}_initstate_{ris}" + (f"_noise_{noise}" if noise else "")
                if name in seen:
                    continue
                seen.add(name)
                parts = ["照明/背景", "カメラ"] + (["RIS"] if ris != "0" else []) + (["ノイズ"] if noise else [])
                res.append({"name": name, "category": "Composite", "base": b, "parts": "+".join(parts)})
        out[suite] = [{"name": r["name"], "category": r["category"], "parts": r["parts"]} for r in res]
        print(f"{suite}: 基タスク {len({r['base'] for r in res})} / 組み合わせ {len(res)}")
    json.dump(out, open(a.out, "w"), indent=0, ensure_ascii=False)
    print("→", a.out)


if __name__ == "__main__":
    main()
