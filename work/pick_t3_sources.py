#!/usr/bin/env python3
"""T3採取のソースを**種類で層化**して選び、同時に「足りない素材」を書き出す。

監査(2026-09-01)の結論:
- 生成器 `gen_reverse_bddl.py` は 19種の置き場を扱えており、`t3_bal` は既に
  tray/stove/cabinet/wine_rack まで含んでいる。**タスク側は詰まっていない**。
- 詰まっているのは**順方向デモのプール**。`pool_pi05` の 2,547本のうち T3化できるのは
  1,029本で、素タスクは **16種**・置き場は plate/cabinet_top/bowl の **3種**しかない。
  対象物の 73% が akita_black_bowl。**公式T3の tray / shelf は 0 本**。
→ 出力2つ: ①いま採れる分を層化した採取リスト ②順方向デモを採りに行くべきタスク一覧
"""
from __future__ import annotations
import collections, json, re, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
SURVEY = R / "work/evalcfg/t3_source_survey.json"
BDDL_ROOT = Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"
PER_TASK = int(sys.argv[1]) if len(sys.argv) > 1 else 12   # 素タスクあたりの上限

_ON = re.compile(r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)")
_GOAL = re.compile(r"\(:goal(.*?)\n\s*\)\s*\n", re.S)
_INIT = re.compile(r"\(:init(.*?)\n\s*\)\s*\n", re.S)
_ENT = re.compile(r"\(:(objects|fixtures)(.*?)\n\s*\)\s*\n", re.S)
_STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                    r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                    r"|_noise_\d+$")


def is_table(n: str) -> bool:
    n = n.lower()
    return (("table" in n and "region" in n) or "main_table" in n
            or n.endswith("_table_center") or n.startswith("floor_"))


def t3able(text: str):
    """(対象物, 置き場, 置き場の種別) を返す。逆転先が机でなければ None。"""
    mg, mi = _GOAL.search(text), _INIT.search(text)
    if not (mg and mi):
        return None
    ents = {}
    for kind, body in _ENT.findall(text):
        for o in re.findall(r"([a-z0-9_]+_\d+)", body):
            ents[o] = kind
    for a, b in _ON.findall(mg.group(1)):
        k = ents.get(b) or next((v for o, v in ents.items() if b.startswith(o + "_")), None)
        if not k:
            continue
        home = next((y for x, y in _ON.findall(mi.group(1)) if x == a), "")
        if not is_table(home):
            continue
        return a, re.sub(r"_(\d+)(_|$)", r"\2", b), k
    return None


def main() -> int:
    rows = json.load(open(SURVEY))
    # ① いま採れる分を素タスクで層化（黒椀の水増しに支配されないように上限を掛ける）
    by = collections.defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    picked = []
    for t, rs in sorted(by.items()):
        rs.sort(key=lambda r: r["file"])
        step = max(1, len(rs) // PER_TASK)
        picked += rs[::step][:PER_TASK]
    out1 = R / "work/evalcfg/t3_sources_strat.txt"
    out1.write_text("\n".join(r["file"] for r in picked) + "\n")
    print(f"① 採取リスト {len(picked)} 本 → {out1.name}")
    for k in ("task", "holder", "obj"):
        c = collections.Counter(r[k] for r in picked)
        print(f"   {k}: {len(c)} 種 / 最頻 {c.most_common(1)[0][1]} 本")

    # ② 順方向デモが無い T3化可能タスクを洗い出す
    have = {r["task"] for r in rows}
    fam = collections.defaultdict(set)
    for p in BDDL_ROOT.rglob("*.bddl"):
        got = t3able(p.read_text())
        if not got:
            continue
        _, holder, kind = got
        fam[(kind, holder)].add(_STRIP.sub("", p.stem))
    lines, n_new = [], 0
    print(f"\n② 順方向デモが無い T3化可能タスク（置き場の種類ごと）")
    for (kind, holder), tasks in sorted(fam.items(), key=lambda kv: -len(kv[1])):
        miss = sorted(t for t in tasks if t not in have)
        mark = "★" if holder in ("wooden_tray_contain_region",
                                 "wooden_two_layer_shelf_top_region",
                                 "wooden_two_layer_shelf_top_side",
                                 "plate") else " "
        print(f"  {mark} [{kind:8s}] {holder:36s} 既有 {len(tasks)-len(miss):2d} / 不足 {len(miss):3d}")
        lines += [f"{holder}\t{t}" for t in miss]
        n_new += len(miss)
    out2 = R / "work/evalcfg/t3_forward_needed.txt"
    out2.write_text("\n".join(lines) + "\n")
    print(f"\n   → {n_new} タスクの順方向デモが未収集: {out2.name}")
    print("   ★ = 公式T3の4例題が使う置き場（tray / shelf / plate）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
