#!/usr/bin/env python3
"""task_meta.json（task_id → {suite, category}）をタスク名から再構成する。

★ 経緯。元の task_meta.json は GCP のディスクにあり、予選終了後に削除した。
  カテゴリ情報は学習データの配合に必須なので、タスク名の接尾辞から復元する。

★ 判定規則を間違えると次の学習データが丸ごと汚染される。そこで
  work/eval7/T1_TASKS_7cat.csv（正解が分かっている 70 タスク）で規則を検証し、
  **一致率 100% でなければ書き出さない**。

LIBERO-plus は摂動の種別をタスク名の接尾辞に埋めている:
    _table_N                              Background Textures
    _light_N                              Light Conditions
    _noise_N                              Sensor Noise
    _language_N_...                       Language Instructions
    _levelN_sampleN                       Objects Layout
    _view_a_b_c_d_e_initstate_N           view が非ゼロ → Camera Viewpoints
                                          view がゼロで initstate 非ゼロ → Robot Initial States
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent.parent

VIEW_RE = re.compile(r"_view_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_initstate_(\d+)$")


def classify(task_id: str) -> str | None:
    """タスク名からカテゴリを決める。判定できなければ None。"""
    t = task_id
    if re.search(r"_noise_\d+$", t):
        return "Sensor Noise"
    if re.search(r"_light_\d+$", t):
        return "Light Conditions"
    # 背景は _table_N と _tb_N の 2 表記がある（後者は略記）
    if re.search(r"_(?:table|tb)_\d+$", t):
        return "Background Textures"
    # 物体配置は _levelN_sampleN（配置変更）と _add_N（物体追加）の 2 系統
    if re.search(r"_level\d+_sample\d+$", t) or re.search(r"_add_\d+$", t):
        return "Objects Layout"
    m = VIEW_RE.search(t)
    if m:
        # 言語摂動は view 表記の前に _language_N が入る
        if re.search(r"_language_\d+_view_", t):
            return "Language Instructions"
        a, b, c, d, e, init = (int(x) for x in m.groups())
        # 視点が既定（0,0,100,0,0）なら摂動は初期姿勢側
        if (a, b, c, d, e) == (0, 0, 100, 0, 0):
            return "Robot Initial States" if init != 0 else None
        return "Camera Viewpoints"
    if re.search(r"_language_\d+$", t):
        return "Language Instructions"
    return None


def main() -> int:
    gold = {r["task_id"]: (r["category"], r["suite"])
            for r in csv.DictReader((R / "work/eval7/T1_TASKS_7cat.csv").open())}
    ok = bad = un = 0
    misses = []
    for tid, (cat, _suite) in gold.items():
        got = classify(tid)
        if got is None:
            un += 1; misses.append((tid, cat, "判定不能"))
        elif got == cat:
            ok += 1
        else:
            bad += 1; misses.append((tid, cat, got))
    print(f"検証（正解 {len(gold)} タスク）: 一致 {ok} / 不一致 {bad} / 判定不能 {un}")
    for tid, want, got in misses[:12]:
        print(f"  期待 {want:<22} 判定 {got:<22} {tid[-46:]}")
    if bad or un:
        print("\n★ 規則が不完全。書き出しは行わない。")
        return 1

    tc = json.load((R / "work/evalcfg/tc.json").open())
    meta, n_un = {}, 0
    # tc.json は suite → [{id, name, ...}, ...] の配列。タスク名は "name"
    for suite, entries in tc.items():
        ids = [e["name"] for e in entries if isinstance(e, dict) and "name" in e]
        for tid in ids:
            c = classify(tid)
            if c is None:
                n_un += 1
                continue
            meta[tid] = {"suite": suite, "category": c}
    out = R / "work/evalcfg/task_meta.json"
    json.dump(meta, out.open("w"), ensure_ascii=False)
    print(f"\n書き出し {out}  {len(meta):,} タスク（判定不能で除外 {n_un:,}）")
    from collections import Counter
    for c, n in Counter(v["category"] for v in meta.values()).most_common():
        print(f"    {c:<24}{n:>7,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
