#!/usr/bin/env python3
"""bal レグの中間 ckpt 曲線を、既存レシピ(f5b)の曲線と同じ step で並べた表にする。

    python oft_gpu/bal_curve.py --res /workspace/parc/state/results --out results/bal_curve.md
    python oft_gpu/bal_curve.py --res ... --leg t1bal --out results/t1bal_curve.md --ab results/ab_curve.md

読むもの: <res>/eval_<leg><step>_t2/*.npz と <res>/eval_<leg><step>_t1r/*.npz(--leg、既定 bal)
         (collect_dpo.py の出力。meta.episodes[].success は既に done AND not collided)。
         step=0 はベース(公開重みそのまま)。
--ab:    results 配下の**全レグ**(eval_<leg><step>_* を持つもの。leg は末尾が英字)の同 step を
         横に並べた表(t2 40 / 34 タスク=Objects Layout 除外 / t1_ruler / カテゴリ別)を別ファイルに出す。
         レグ名は末尾が英字であること(t1bal0 → leg=t1bal, step=0 と分解するため)。
参照:    f5b(pool_pi05+dpo_data、36,000 step)の曲線は memory
         parc2026-scale-wins-t1-t2 の実測値を定数で持つ(対応 t2 136 本、seed 200-203)。
         t1 側の参照は t1_tasks.txt(20 タスク)で測ったもので、bal の t1_ruler(90 タスク)とは
         **物差しが違う**ので別欄に「参考」として載せるだけ。同じ物差しの比較は step=0 との差で行う。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# f5b 曲線(2026-09-01 確定)。(成功率%, 衝突数, jerk 中央値)。対応 t2=136 本、対応 t1=80 本(t1_tasks 20)
REF_T2 = {0: (50.7, 45, 547.3), 2000: (61.8, 37, 499.8), 9000: (66.2, 31, 501.8),
          18000: (72.1, 27, 510.9), 27000: (72.8, 31, 522.0), 36000: (68.4, 34, 540.1)}
REF_T1 = {2000: (78.8, 11, 411.8), 9000: (76.2, 11, 441.0), 18000: (85.6, 10, 449.7),
          27000: (78.8, 10, 490.7), 36000: (85.0, 10, 480.7)}
CATS = ["Robot Initial States", "Camera Viewpoints", "Sensor Noise", "Objects Layout",
        "Light Conditions", "Background Textures", "Language Instructions"]


def load_dir(d: Path):
    """→ (rows=[(task, cat, success, collided, jerk)], n_files)"""
    rows = []
    n = 0
    for f in sorted(d.glob("*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        n += 1
        for e in m.get("episodes", []):
            rows.append((m["task_id"], m.get("category", "?"), bool(e.get("success")),
                         bool(e.get("collided")), e.get("jerk")))
    return rows, n


def summ(rows):
    if not rows:
        return None
    ok = sum(1 for r in rows if r[2] and not r[3])
    col = sum(1 for r in rows if r[3])
    js = [r[4] for r in rows if isinstance(r[4], (int, float)) and r[4] == r[4]]
    return {"n": len(rows), "ok": ok, "sr": 100.0 * ok / len(rows), "col": col,
            "jerk": float(np.median(js)) if js else float("nan"),
            "tasks": len({r[0] for r in rows})}


def fmt(s):
    return "—" if s is None else f"{s['sr']:.1f}% ({s['ok']}/{s['n']}) 衝突{s['col']} jerk{s['jerk']:.1f}"


def fmt_short(s):
    return "—" if s is None else f"{s['sr']:.1f}% ({s['ok']}/{s['n']}) c{s['col']} j{s['jerk']:.0f}"


LEG_RE = re.compile(r"^eval_([a-z][a-z0-9_]*[a-z_])(\d+)_(t2|t1r)$")


def scan_legs(R: Path):
    """→ {leg: {step: {"t2": rows, "t1r": rows}}}。eval_<leg><step>_<set> を全部読む(symlink 可)。"""
    legs = defaultdict(lambda: defaultdict(dict))
    for d in sorted(R.iterdir()):
        m = LEG_RE.match(d.name)
        if not m or not d.is_dir():
            continue
        leg, step, st = m.group(1), int(m.group(2)), m.group(3)
        legs[leg][step][st], _ = load_dir(d)
    return legs


def ab_table(R: Path, out: Path, ref_leg: str = "bal") -> str:
    """全レグ横並び。列 = レグ(ref_leg を先頭)、行 = step。"""
    legs = scan_legs(R)
    if not legs:
        return ""
    names = ([ref_leg] if ref_leg in legs else []) + sorted(l for l in legs if l != ref_leg)
    steps = sorted({s for l in names for s in legs[l]})
    L = [f"# 全レグ横並び(results/eval_<leg><step>_*、レグ {len(names)}: " + ", ".join(names) + ")", "",
         "成功 = done AND not collided。同じ物差し(タスク・seed 同一)なので**同じ行の差だけ**を読む。"
         "「34 タスク」は対応 t2 から Objects Layout を除いたもの(init 次元不一致で落ちる 6 タスクの影響を消す)。"
         "step 0 はベース(レグ間で同一。LEG≠bal は bal の eval_bal0_* を symlink で再利用)。", ""]

    def section(title, key, filt=None):
        nonlocal L
        L += [f"## {title}", "", "| step | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for st in steps:
            cells = []
            for l in names:
                rows = legs[l].get(st, {}).get(key)
                if rows is not None and filt:
                    rows = [r for r in rows if filt(r)]
                cells.append(fmt_short(summ(rows) if rows else None))
            if any(c != "—" for c in cells):
                L.append(f"| {st:,} | " + " | ".join(cells) + " |")
        L.append("")

    section("対応 t2(40 タスク × EVAL_EPS。実測は 34 前後)", "t2")
    section("対応 t2 のうち 34 タスク(Objects Layout 除外)", "t2", lambda r: r[1] != "Objects Layout")
    section("対応 t1(t1_ruler 90 タスク)", "t1r")
    # カテゴリ別: t2 と t1r を合わせ、カテゴリ × step × レグ(成功/本数)
    L += ["## カテゴリ別(t2 + t1_ruler を合算、成功/本数)", ""]
    for c in CATS:
        rows_any = any(r[1] == c for l in names for st in legs[l] for k in legs[l][st] for r in legs[l][st][k])
        if not rows_any:
            continue
        L += [f"### {c}", "", "| step | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for st in steps:
            cells = []
            for l in names:
                rs = [r for k in legs[l].get(st, {}) for r in legs[l][st][k] if r[1] == c]
                ok = sum(1 for r in rs if r[2] and not r[3])
                cells.append(f"{ok}/{len(rs)} ({100*ok/len(rs):.0f}%)" if rs else "—")
            if any(x != "—" for x in cells):
                L.append(f"| {st:,} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## 測定件数(エピソード数 t2 / t1r)", ""]
    for l in names:
        L.append(f"- {l}: " + ", ".join(f"{st:,}: {len(legs[l][st].get('t2', []))}/{len(legs[l][st].get('t1r', []))}"
                                        for st in sorted(legs[l])))
    L += ["", "表記: 成功率 (成功/本数) c=衝突数 j=jerk 中央値。", ""]
    txt = "\n".join(L)
    out.write_text(txt)
    return txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="bal(7 カテゴリ均等・1 エポック)")
    ap.add_argument("--leg", default="bal", help="読む eval_<leg><step>_* のレグ名(既定 bal)")
    ap.add_argument("--ab", default="", help="全レグ横並び表(ab_curve.md)の出力先。指定時だけ書く")
    a = ap.parse_args()
    R = Path(a.res)
    leg = a.leg
    if a.ab:
        if ab_table(R, Path(a.ab), ref_leg="bal"):
            print(f"全レグ横並び → {a.ab}")
        else:
            print(f"(eval_<leg><step>_* が無いので {a.ab} は書かない)", file=sys.stderr)
    steps = set()
    for st in ("t2", "t1r"):
        for d in R.glob(f"eval_{leg}*_{st}"):
            m = re.match(rf"eval_{re.escape(leg)}(\d+)_{st}$", d.name)
            if m:
                steps.add(int(m.group(1)))
    if not steps:
        print(f"★ eval_{leg}*_t2 / _t1r が無い: {R}", file=sys.stderr)
        return 1
    data = {}
    for s in sorted(steps):
        t2, n2 = load_dir(R / f"eval_{leg}{s}_t2") if (R / f"eval_{leg}{s}_t2").is_dir() else ([], 0)
        t1, n1 = load_dir(R / f"eval_{leg}{s}_t1r") if (R / f"eval_{leg}{s}_t1r").is_dir() else ([], 0)
        data[s] = {"t2": summ(t2), "t1r": summ(t1), "t2rows": t2, "n2": n2, "n1": n1}

    all_steps = sorted(set(data) | set(REF_T2) | set(REF_T1))
    L = [f"# {a.title} の規模曲線 vs 既存レシピ f5b", "",
         "成功 = done AND not collided(collect_dpo)。対応 t2 = `t2_tasks.txt` 40 タスク × EVAL_EPS "
         "(seed 200〜)、うち Objects Layout 6 タスクは init 次元不一致で落ちるので実測は 34 タスク前後。"
         "t1_ruler = `t1_ruler_tasks.txt` 90 タスク。f5b の t1 参照は **t1_tasks 20 タスク**で測ったもので物差しが違う(参考)。",
         "", "## 対応 t2(同じ物差し: タスク・seed 同一)", "",
         f"| step | {leg} t2 | f5b t2(参照) |", "|---|---|---|"]
    for s in all_steps:
        b = data.get(s, {}).get("t2")
        r = REF_T2.get(s)
        rs = f"{r[0]:.1f}% 衝突{r[1]} jerk{r[2]:.1f}" if r else "—"
        if b is None and r is None:
            continue
        L.append(f"| {s:,} | {fmt(b)} | {rs} |")
    L += ["", f"## 対応 t1({leg} は t1_ruler 90 タスク / f5b 参照は t1_tasks 20 タスク = 別物差し)", "",
          f"| step | {leg} t1_ruler | f5b t1_tasks(参考) |", "|---|---|---|"]
    for s in all_steps:
        b = data.get(s, {}).get("t1r")
        r = REF_T1.get(s)
        rs = f"{r[0]:.1f}% 衝突{r[1]} jerk{r[2]:.1f}" if r else "—"
        if b is None and r is None:
            continue
        L.append(f"| {s:,} | {fmt(b)} | {rs} |")
    # カテゴリ別(t2)
    L += ["", "## 対応 t2 カテゴリ別(成功/本数)", ""]
    have = [s for s in sorted(data) if data[s]["t2rows"]]
    if have:
        cats = [c for c in CATS if any(r[1] == c for s in have for r in data[s]["t2rows"])]
        L.append("| step | " + " | ".join(cats) + " |")
        L.append("|---|" + "---|" * len(cats))
        for s in have:
            by = defaultdict(list)
            for r in data[s]["t2rows"]:
                by[r[1]].append(r)
            cells = []
            for c in cats:
                rs_ = by.get(c, [])
                ok = sum(1 for r in rs_ if r[2] and not r[3])
                cells.append(f"{ok}/{len(rs_)}" if rs_ else "—")
            L.append(f"| {s:,} | " + " | ".join(cells) + " |")
    L += ["", "## 測定件数(npz ファイル数 = タスク数)", ""]
    for s in sorted(data):
        L.append(f"- step {s:,}: t2 {data[s]['n2']} タスク / t1_ruler {data[s]['n1']} タスク")
    L += ["", "注: 18,000/27,000/36,000 の差は手元の分解能では区別できない(memory parc2026-scale-wins-t1-t2 の訂正)。"
          "衝突は success の分母側に既に入っている(二重計上しない)。jerk は step とともに単調悪化する既知の傾向。", ""]
    Path(a.out).write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
