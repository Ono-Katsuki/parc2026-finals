#!/usr/bin/env python3
"""チェーン結果の集計。~/data/parc/results を読んで summary.md を書く。

集めるもの:
  tier1_*.json           公式 evaluate.sh の結果(または生ログ)
  t3_<name>_{holdout,official}.json   eval_t3_policy の行リスト
  eval_<name>/           collect_dpo 評価ディレクトリ(npz, meta.episodes)
出すもの:
  - Track×モデルの成功率表(tier1 / tier2)
  - T2 対応比較(soup 基準との不一致数 = McNemar の材料)
  - タスク別 advantage 表(F10): 各タスクで soup と候補の成功差
  - jerk / sparc の中央値(採点の smooth 項の代理)
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_eval_dir(d: Path):
    """collect_dpo 出力 → {task: [ep dict]}"""
    out = defaultdict(list)
    for f in sorted(d.glob("*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        for e in m.get("episodes", []):
            e["category"] = m.get("category", "?")
            out[m["task_id"]].append(e)
    return out


def sr(eps):
    ok = sum(1 for e in eps if e.get("success") and not e.get("collided"))
    return ok, len(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    # ★ 09/30 ユーザーの指示: 比べる相手の結果(meta だけ)を kit に同梱。--res に同じ名前があればそちらを使う
    ap.add_argument("--ref", default=str(Path(__file__).resolve().parents[1] / "work/evalcfg/ref_results"))
    a = ap.parse_args()
    R = Path(a.res)
    L = ["# OFT GPU チェーン結果", ""]

    # --- tier1 ---
    L += ["## Tier1: 公式 evaluate.sh (採点同型)", "",
          "| zip | track | overall | 備考 |", "|---|---|---|---|"]
    for f in sorted(R.glob("tier1_*.json")):
        m = re.match(r"tier1_(.+)_(track\d)", f.stem)
        name, tr = m.groups() if m else (f.stem, "?")
        try:
            j = json.loads(f.read_text())
            trs = j.get("tracks", [j] if "overall_score" in j else [])
            for t in trs:
                L.append(f"| {name} | {t.get('track', tr)} | "
                         f"{t.get('overall_score', '?')} | "
                         f"sr={t.get('success_rate', '?')} |")
        except Exception:
            L.append(f"| {name} | {tr} | (JSONでない→ログ参照) | |")
    L.append("")

    # --- T3 tier2 ---
    L += ["## Tier2 T3 (holdout 50×2 / 公式例題 ×4)", "",
          "| model | set | 成功 | done | 衝突 | lift>3cm | 接近<5cm |", "|---|---|---|---|---|---|---|"]
    for f in sorted(R.glob("t3_*_*.json")):
        try:
            rows = json.loads(f.read_text())
        except Exception:
            continue
        m = re.match(r"t3_(.+)_(holdout|official)", f.stem)
        name, s = m.groups() if m else (f.stem, "?")
        n = len(rows)
        ok = sum(1 for r in rows if r["done"] and not r["collided"])
        L.append(f"| {name} | {s} | {ok}/{n} | {sum(1 for r in rows if r['done'])} | "
                 f"{sum(1 for r in rows if r['collided'])} | "
                 f"{sum(1 for r in rows if r.get('obj_lift_max', 0) > 0.03)} | "
                 f"{sum(1 for r in rows if r.get('ee_to_obj_min', 9) < 0.05)} |")
    L.append("")

    # --- T1/T2 tier2 ---
    dirs = {d.name[5:]: load_eval_dir(d) for d in sorted(R.glob("eval_*")) if d.is_dir()}
    if a.ref and Path(a.ref).is_dir():
        for d in sorted(Path(a.ref).glob("eval_*")):
            if d.is_dir() and d.name[5:] not in dirs:
                dirs[d.name[5:]] = load_eval_dir(d)
    L += ["## Tier2 T1/T2 (paired seed0=200)", "",
          "| model | タスク | 成功率 | 衝突 | jerk中央値 | sparc中央値 |", "|---|---|---|---|---|---|"]
    for name, tasks in dirs.items():
        eps = [e for v in tasks.values() for e in v]
        if not eps:
            continue
        ok, n = sr(eps)
        jerks = [e["jerk"] for e in eps if e.get("jerk") is not None]
        sparcs = [e["sparc"] for e in eps if e.get("sparc") is not None]
        L.append(f"| {name} | {len(tasks)} | {ok}/{n} = {ok/max(n,1)*100:.1f}% | "
                 f"{sum(1 for e in eps if e.get('collided'))} | "
                 f"{np.median(jerks):.0f} | {np.median(sparcs):.2f} |"
                 if jerks else
                 f"| {name} | {len(tasks)} | {ok}/{n} | - | - | - |")
    L.append("")

    # --- 対応比較 + advantage 表(F10) ---
    base = dirs.get("soup_t2")
    if base:
        L += ["## soup_t2 基準の対応比較 (同タスク・同シード)", ""]
        for name, tasks in dirs.items():
            if name == "soup_t2" or "t2" not in name:
                continue
            win = lose = 0
            adv = []
            for t in tasks:
                if t not in base:
                    continue
                a_ok, a_n = sr(tasks[t])
                b_ok, b_n = sr(base[t])
                if a_n == 0 or b_n == 0:
                    continue
                d = a_ok - b_ok
                if d > 0:
                    win += d
                elif d < 0:
                    lose += -d
                if d != 0:
                    adv.append((d, t, tasks[t][0].get("category", "?")))
            L.append(f"### {name} vs soup_t2: 勝ちエピソード {win} / 負け {lose} "
                     f"(不一致 {win+lose}。±で差の実在を見る)")
            for d, t, c in sorted(adv):
                L.append(f"  - {'+' if d > 0 else ''}{d} [{c}] {t[:70]}")
            L.append("")

    L += track_table(dirs)
    L += diag_l90(dirs)
    L += diag_mode(dirs)
    L += diag_nohr(dirs)
    L += diag_spec(dirs)
    L += cmp_main_by_track(dirs)
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"summary → {a.out} ({len(L)} 行)")


def _mcnemar_p(b, c):
    """両側の正確 McNemar(二項 n=b+c, p=0.5)。"""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


# ★ 09/30(点検 4 回目): 物差しの全数(タスク × エピソード)。対がこれより少ない(タスクの環境失敗・読めない npz・動きぶれを抜いた測定)と、
#   判定は残りの対だけで読んでいる。以前は「N 本の対」の数字だけで、欠けに気づけなかった
FULL_PAIRS = {"t2": 40 * 4, "t1r": 90 * 4, "l90b": 112 * 2}
# ★ 09/30(ユーザーの指示): 本番の T1 / T2 は LIBERO-90 も出題するので、トラックの物差しは
#   LIBERO-plus の物差し(T1 = t1r、T2 = t2)+ l90b のうちそのトラックのカテゴリ(T1 46 タスク・T2 81 タスク。RIS は両方)
T1_CATS = ("Background Textures", "Light Conditions", "Robot Initial States")
T2_CATS = ("Robot Initial States", "Camera Viewpoints", "Sensor Noise", "Objects Layout")
TRACKS = {"T1": ("t1r", T1_CATS), "T2": ("t2", T2_CATS)}


W90 = 0.3   # ★ 09/30 ユーザーの指示: トラックのスコアで LIBERO-90 の成功率に掛ける重み


def _paired_diffs(A, B, cats=None):
    """同じタスク・同じ seed の対の (A 成功 − B 成功) の配列と A・B の成功数。cats を渡すとそのカテゴリのタスクだけ。"""
    d, sa, sb = [], 0, 0
    for t in set(A) & set(B):
        if cats is not None and not (A[t] and A[t][0].get("category") in cats):
            continue
        ea = {e.get("seed"): e for e in A[t]}; eb = {e.get("seed"): e for e in B[t]}
        for s_ in set(ea) & set(eb):
            oa = int(bool(ea[s_].get("success") and not ea[s_].get("collided")))
            ob = int(bool(eb[s_].get("success") and not eb[s_].get("collided")))
            d.append(oa - ob); sa += oa; sb += ob
    return np.array(d, dtype=np.int64), sa, sb


def track_cmp(dirs, a, b, track, n_perm=20000):
    """a と b のトラックのスコア S = (LIBERO-plus の成功率 + W90 × LIBERO-90 の成功率) / (1 + W90) を対(同じタスク・同じ seed)で比べる。
    有意性は対の勝ち負けを入れ替える並べ替え検定(重みが同じなら McNemar と同じ)。どちらかの物差しが無ければ None。"""
    lp, cats = TRACKS[track]
    A1, B1, A9, B9 = dirs.get(f"{a}_{lp}"), dirs.get(f"{b}_{lp}"), dirs.get(f"{a}_l90b"), dirs.get(f"{b}_l90b")
    if not (A1 and B1 and A9 and B9):
        return None
    d1, a1, b1 = _paired_diffs(A1, B1)
    d9, a9, b9 = _paired_diffs(A9, B9, cats)
    if not len(d1) or not len(d9):
        return None
    w1, w9 = 1 / (1 + W90) / len(d1) * 100, W90 / (1 + W90) / len(d9) * 100
    sa, sb = a1 * w1 + a9 * w9, b1 * w1 + b9 * w9
    x = np.concatenate([np.abs(d1[d1 != 0]) * w1, np.abs(d9[d9 != 0]) * w9])
    p = 1.0
    if len(x):
        rng = np.random.default_rng(20260930)
        null = np.concatenate([(rng.integers(0, 2, size=(min(2000, n_perm - i), len(x))) * 2 - 1) @ x for i in range(0, n_perm, 2000)])
        p = float((np.sum(np.abs(null) >= abs(sa - sb) - 1e-9) + 1) / (n_perm + 1))
    return {"sa": sa, "sb": sb, "d": sa - sb, "p": p, "n1": len(d1), "n9": len(d9), "a1": a1, "b1": b1, "a9": a9, "b9": b9}


def track_line(dirs, a, b, track):
    """a と b のトラックのスコアの対応比較の 1 行と (差, p)。どちらかが無ければ (行, None)。"""
    lp = TRACKS[track][0]
    r = track_cmp(dirs, a, b, track)
    if not r:
        return f"- {track}: 片方が無い({lp} と l90b の両方が要る: {a} / {b})", None
    full9 = {"T1": 46 * 2, "T2": 81 * 2}[track]
    short = (f" ★ 対が全数より少ない({lp} {r['n1']}/{FULL_PAIRS[lp]}、LIBERO-90 {r['n9']}/{full9})"
             if r["n1"] < FULL_PAIRS[lp] or r["n9"] < full9 else "")
    return (f"- **{track}**(スコア = {lp} + {W90} × l90b の {track} のカテゴリ): {a} {r['sa']:.1f} / {b} {r['sb']:.1f}(差 {r['d']:+.1f}、"
            f"並べ替え p = {r['p']:.3f})。内訳 {lp} {r['a1']}/{r['n1']} vs {r['b1']}/{r['n1']}、"
            f"LIBERO-90 {r['a9']}/{r['n9']} vs {r['b9']}/{r['n9']}" + short), (r["d"], r["p"])


def track_table(dirs, base="r2main"):
    """全レッグのトラック別のスコア(LIBERO-90 を W90 の重みで含める)と、base との対応比較。"""
    legs = [l for l in ("r1sub", "r2main", "r2no90", "r2nohr", "r2mode", "r2t1", "r2t2", "r2eb", "r2t1eb", "r2t2eb")
            if any(k.startswith(l + "_") for k in dirs)]
    if not legs:
        return []
    out = [f"## トラック別のスコア(LIBERO-90 を {W90} の重みで含める)", "",
           f"スコア = (LIBERO-plus の成功率 + {W90} × LIBERO-90 の成功率) / {1 + W90:g}(LIBERO-90 は {W90 / (1 + W90) * 100:.0f}%)。"
           "T1 = t1r + l90b の照明・背景・RIS(46 タスク)、T2 = t2 + l90b の RIS・カメラ・ノイズ・物体配置(81 タスク)。"
           f"{base} との比較は対(同じタスク・同じ seed)の並べ替え検定。本番の LIBERO-90 の割合は不明(R1 は 33 タスク中 1 以下)。"
           "r1sub = R1 の T1/T2 提出(f5rep 27k。t2・t1r は Runpod、l90b は Mac で測った。box とはビット一致しないので幅を持たせて読む。"
           "R2 の 6 本は rb プール(物差しと同じ基タスクの Mac 収集)入りなので、R1 との差は楽観側)。", "",
           f"| レッグ | T1 スコア | t1r | T1 の LIBERO-90 | T1 vs {base} | T2 スコア | t2 | T2 の LIBERO-90 | T2 vs {base} |",
           "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{x[0]}/{x[1]}" if x[1] else "-"
    for leg in legs:
        row = [leg]
        for track, (lp, cats) in TRACKS.items():
            a = sr([e for v in dirs.get(f"{leg}_{lp}", {}).values() for e in v])
            l9 = sr([e for v in dirs.get(f"{leg}_l90b", {}).values() for e in v if e.get("category") in cats])
            sc = f"{(a[0] / a[1] + W90 * l9[0] / l9[1]) / (1 + W90) * 100:.1f}" if a[1] and l9[1] else "-"
            cmpv = "-"
            if leg != base:
                r = track_cmp(dirs, leg, base, track)
                if r:
                    cmpv = f"{r['d']:+.1f}(p={r['p']:.3f})"
            row += [sc, f(a), f(l9), cmpv]
        out.append("| " + " | ".join(row) + " |")
    return out + [""]


def _short(ruler, n):
    full = FULL_PAIRS.get(ruler)
    return f" ★ 対が全数 {full} 本より {full - n} 本少ない(欠けたタスクは box の ~/data/parc/eval_<名前>.log を見る)" if full and n < full else ""


def _pairs(A, B):
    """同じタスク・同じ seed の対 → (A だけ成功, B だけ成功, 両方, どちらも失敗, カテゴリ別 {cat: [A 成功, B 成功, 本数]})。"""
    win = lose = both = neither = 0
    cat = defaultdict(lambda: [0, 0, 0])
    for t in set(A) & set(B):
        ea = {e.get("seed"): e for e in A[t]}; eb = {e.get("seed"): e for e in B[t]}
        for s in set(ea) & set(eb):
            oa = bool(ea[s].get("success") and not ea[s].get("collided"))
            ob = bool(eb[s].get("success") and not eb[s].get("collided"))
            c = cat[ea[s].get("category", "?")]; c[0] += oa; c[1] += ob; c[2] += 1
            win += oa and not ob; lose += ob and not oa; both += oa and ob; neither += not (oa or ob)
    return win, lose, both, neither, cat


def diag_l90(dirs, a="r2main", b="r2no90"):
    """★ 09/30 LIBERO-90 を入れるかの診断(ユーザーの指示)。r2main(LIBERO-90 25%)と r2no90(抜く)を
    同じタスク・同じ seed で対応比較する。★ 09/30 19:55 読み方を変えた(結果を見る前、ユーザーの指示
    「多分プラスが重いから90に0.3かけてスコア化とかが良いかと」): トラックのスコア(LIBERO-plus + 0.3 × LIBERO-90)で読む。
      入れる   : T1・T2 のどちらのスコアも有意に下がらない(差 < 0 ∧ p < 0.05 でない)∧ 差の合計(T1 + T2)が 0 より大きい
      入れない : それ以外
    (以前の読み方 = l90b +10pt ∧ t1r・t2 が有意に下がらない、と 18k → 36k の量の点は参考に並べる。records/2026-09-30/l90_diag.md)"""
    out = ["## LIBERO-90 の診断: r2main(LIBERO-90 25%)vs r2no90(抜く)", "",
           "※ 最初の組の 4 本(r2main / r2no90 / r2nohr / r2mode)は rb プール(物差しと同じ基タスクの Mac 収集)入り。"
           "物差しの絶対値は楽観側なので rb を入れていないモデル(R1 の提出物など)との比較は割り引いて読む。4 本の間の比較は公平。", ""]
    rows = {}
    for ruler in ("t2", "t1r", "l90b"):
        A, B = dirs.get(f"{a}_{ruler}"), dirs.get(f"{b}_{ruler}")
        if not A or not B:
            out.append(f"- {ruler}: 片方が無い({a}_{ruler} {'あり' if A else '無し'} / {b}_{ruler} {'あり' if B else '無し'})")
            continue
        win, lose, both, neither, cat = _pairs(A, B)
        n = win + lose + both + neither
        pa, pb = (win + both) / max(n, 1) * 100, (lose + both) / max(n, 1) * 100
        p = _mcnemar_p(win, lose)
        rows[ruler] = (pa - pb, p)
        out.append(f"- **{ruler}**: {a} {pa:.1f}% / {b} {pb:.1f}%(差 {pa - pb:+.1f}pt、{n} 本の対)。"
                   f"{a} だけ成功 {win} / {b} だけ成功 {lose} → McNemar p = {p:.3f}" + _short(ruler, n))
        out += [f"    - {k[:22]}: {v[0]}/{v[2]} vs {v[1]}/{v[2]}" for k, v in sorted(cat.items())]
    # 量と効き: l90b を LIBERO-90 の学習量の順に並べる(r2main の 18k は eval レーンが待ちの間に測る途中 ckpt)
    out += ["", "l90b を LIBERO-90 の学習量の順に(各自の全エピソード):"]
    # ★ soup_l90b は box の baseline(08/28 に payload へ上げた finals_sub の weights/soup。R1 の提出物 f5rep 27k ではない)。
    #   09/30 時点で weights/soup は HF に無く、baseline の評価は飛ぶ(SKIP_BASE)ので、この行は通常「無し」
    for lab, key in (("baseline soup(08/28 の payload)", "soup_l90b"), (f"{b} 36k(LIBERO-90 なし)", f"{b}_l90b"),
                     (f"{a} 18k(LIBERO-90 を半分の量)", f"{a}_c18000_l90b"), (f"{a} 36k", f"{a}_l90b")):
        eps = [e for v in dirs.get(key, {}).values() for e in v]
        ok, n = sr(eps)
        out.append(f"- {lab}: " + (f"{ok}/{n} = {ok / n * 100:.1f}%" if n else "無し"))
    rise = None
    M, F = dirs.get(f"{a}_c18000_l90b"), dirs.get(f"{a}_l90b")
    if M and F:
        win, lose, both, neither, _ = _pairs(F, M)
        n = win + lose + both + neither
        if n:
            rise = (win - lose) / n * 100
            out.append(f"- {a} 18k → 36k: {rise:+.1f}pt({n} 本の対、36k だけ成功 {win} / 18k だけ成功 {lose}、"
                       f"McNemar p = {_mcnemar_p(win, lose):.3f})" + _short("l90b", n))
    out += ["", "トラックのスコア(判定に使う):"]
    tr = {}
    for track in TRACKS:
        line, r = track_line(dirs, a, b, track)
        out.append(line)
        if r:
            tr[track] = r
    if len(tr) == 2:
        hurt = [t for t, (d, p) in tr.items() if d < 0 and p < 0.05]
        tot = sum(d for d, _ in tr.values())
        if hurt:
            v = f"**入れない**: {', '.join(hurt)} のスコアが有意に下がった"
        elif tot > 0:
            v = f"**入れる**: T1・T2 とも有意な低下なし、差の合計 {tot:+.1f}"
        else:
            v = f"**入れない**: 差の合計 {tot:+.1f}(0 以下)"
        out += ["", f"判定: {v}(事前に決めた読み方。l90b 単独と 18k → 36k は参考)"]
    return out + [""]


def _pair_block(dirs, a, b, rulers=("t2", "t1r", "l90b")):
    """a と b を物差しごとに同じタスク・同じ seed で対応比較した行と {ruler: (差 pt, p)}。失敗の内訳(時間切れ = 失敗 ∧ 非衝突)も並べる。"""
    out, rows = [], {}
    for ruler in rulers:
        A, B = dirs.get(f"{a}_{ruler}"), dirs.get(f"{b}_{ruler}")
        if not A or not B:
            out.append(f"- {ruler}: 片方が無い({a}_{ruler} {'あり' if A else '無し'} / {b}_{ruler} {'あり' if B else '無し'})")
            continue
        win, lose, both, neither, _ = _pairs(A, B)
        n = win + lose + both + neither
        pa, pb = (win + both) / max(n, 1) * 100, (lose + both) / max(n, 1) * 100
        p = _mcnemar_p(win, lose)
        rows[ruler] = (pa - pb, p)
        to = {}
        for nm, D in ((a, A), (b, B)):
            eps = [e for v in D.values() for e in v]
            to[nm] = (sum(1 for e in eps if not e.get("success") and not e.get("collided")), sum(1 for e in eps if e.get("collided")))
        out.append(f"- **{ruler}**: {a} {pa:.1f}% / {b} {pb:.1f}%(差 {pa - pb:+.1f}pt、{n} 本の対)。"
                   f"{a} だけ成功 {win} / {b} だけ成功 {lose} → McNemar p = {p:.3f}。"
                   f"時間切れ {to[a][0]} vs {to[b][0]}、衝突 {to[a][1]} vs {to[b][1]}" + _short(ruler, n))
    return out, rows


def _track_rows(dirs, a, b, out):
    tr = {}
    out.append("トラックのスコア(判定に使う):")
    for track in TRACKS:
        line, r = track_line(dirs, a, b, track)
        out.append(line)
        if r:
            tr[track] = r
    return tr


def diag_mode(dirs, a="r2mode", b="r2main"):
    """★ 09/30 r2mode の診断(ユーザーの指示)。r2mode(接近の向きの多数派だけ)と r2main。
    読み方は結果を見る前に決めた(records/2026-09-30/r2mode.md)。★ 09/30 19:55 トラックのスコア(LIBERO-plus + 0.3 × LIBERO-90)で読む:
      採る   : T1・T2 のどちらかのスコアが有意に上がり(p < 0.05)、どちらも有意に下がらない
      採らない: それ以外(差なしも含む。選抜で落とすのは配合の約 3% なので、差が出なければ選抜しない方を残す)"""
    out = ["## r2mode の診断: r2mode(接近の向きの多数派だけ)vs r2main", ""]
    lines, _ = _pair_block(dirs, a, b)
    out += ["物差しごと(参考):"] + lines + [""]
    tr = _track_rows(dirs, a, b, out)
    if len(tr) == 2:
        up = [t for t, (d, p) in tr.items() if d > 0 and p < 0.05]
        down = [t for t, (d, p) in tr.items() if d < 0 and p < 0.05]
        if down:
            v = f"**採らない**: {', '.join(down)} のスコアが有意に下がった"
        elif up:
            v = f"**採る**: {', '.join(up)} のスコアが有意に上がり、下がったトラックは無い → 本命の配合に --mode-major"
        else:
            v = "**採らない**: 有意な差なし(選抜しない方を残す)"
        out += ["", f"判定: {v}(事前に決めた読み方)"]
    return out + [""]


def diag_nohr(dirs, a="r2main", b="r2nohr"):
    """★ 09/30 LIBERO-plus の人手再生を本命 1 エポックに入れるか(ユーザーの指示)。
    r2main(入り)と r2nohr(照明/背景/カメラ/ノイズ・RIS・物体配置・ずれの人手再生を抜く。本数の差も込み)。
    読み方は結果を見る前に決めた(records/2026-09-30/first_batch.md)。★ 09/30 19:55 トラックのスコア(LIBERO-plus + 0.3 × LIBERO-90)で読む:
      抜く   : r2nohr が T1・T2 のどちらかのスコアで有意に上(p < 0.05)、かつもう一方で有意に下がらない
      入れる : それ以外(差なしも含む。人手再生は RIS の 5 基タスク・物体配置の薄い 12 基タスクの被覆を持ち、1 エポックでは露出も増える)"""
    out = ["## 人手再生の診断: r2main(入り)vs r2nohr(LIBERO-plus の人手再生を抜く)", ""]
    lines, _ = _pair_block(dirs, a, b)
    out += ["物差しごと(参考):"] + lines + [""]
    tr = _track_rows(dirs, a, b, out)
    if len(tr) == 2:
        worse = [t for t, (d, p) in tr.items() if d < 0 and p < 0.05]   # r2main が有意に下 = r2nohr が上
        better = [t for t, (d, p) in tr.items() if d > 0 and p < 0.05]
        if worse and not better:
            v = f"**抜く**: r2nohr が {', '.join(worse)} のスコアで有意に上"
        else:
            v = "**入れる**" + (f": {', '.join(better)} のスコアで r2main が有意に上" if better else ": 有意な差なし(被覆と量の分を取る)")
        out += ["", f"判定: {v}(事前に決めた読み方)"]
    return out + [""]


GENERALISTS = ("r2main", "r2no90", "r2nohr", "r2mode")   # 最初の組の全部入り(特化でない)4 本


def track_score(dirs, leg, track):
    """leg のトラックのスコア(全エピソード)。どちらかの物差しが無ければ None。"""
    lp, cats = TRACKS[track]
    a = sr([e for v in dirs.get(f"{leg}_{lp}", {}).values() for e in v])
    l9 = sr([e for v in dirs.get(f"{leg}_l90b", {}).values() for e in v if e.get("category") in cats])
    return (a[0] / a[1] + W90 * l9[0] / l9[1]) / (1 + W90) * 100 if a[1] and l9[1] else None


def diag_spec(dirs):
    """★ 09/30 トラック別の特化(ユーザーの指示)。r2t1(T1 のカテゴリだけ)・
    r2t2(T2 のカテゴリだけ)を、そのトラックのスコアが最も高い全部入り(r2main / r2no90 / r2nohr / r2mode のうち)と対応比較する
    (★ 09/30 20:05 ユーザーの指示。以前は r2main と比べていた)。
    読み方は結果を見る前に決めた(records/2026-09-30/first_batch.md):
      採る   : 自分のトラックのスコアで最強の全部入りより有意に上(並べ替え p < 0.05)→ そのトラックは特化を出す(本命も特化の続きで)
      採らない: それ以外(差なしを含む。全部入りの本命 1 本にまとめる)
    最強は全エピソードのスコアで選ぶ(4 本の最大なので運で高く出やすい = 特化には厳しい側)。まだ測っていない全部入りがあれば、そう書く。"""
    out = ["## トラック別の特化の診断: r2t1 / r2t2 vs そのトラックで最強の全部入り(トラックのスコア)", ""]
    for spec, track in (("r2t1", "T1"), ("r2t2", "T2")):
        sc = {l: track_score(dirs, l, track) for l in GENERALISTS}
        miss = [l for l, v in sc.items() if v is None]
        sc = {l: v for l, v in sc.items() if v is not None}
        if not sc:
            out.append(f"- {track}: 全部入りの {track} のスコアがまだ無い")
            continue
        best = max(sc, key=sc.get)
        out.append(f"- {track} の最強の全部入り: **{best}**({sc[best]:.1f})。候補 " +
                   " / ".join(f"{l} {v:.1f}" for l, v in sorted(sc.items(), key=lambda x: -x[1])) +
                   (f"(★ 未測定: {', '.join(miss)} → 揃ってから読み直す)" if miss else ""))
        line, r = track_line(dirs, spec, best, track)
        out.append(line)
        r1 = track_score(dirs, "r1sub", track)
        if r1 is not None:
            out.append(f"- (参考・判定には使わない)R1 提出の {track} スコア {r1:.1f}")
        if r:
            d, p = r
            if d > 0 and p < 0.05:
                v = f"**採る**: {track} は特化({spec})が最強の全部入り({best})より有意に上 → {track} は特化を出す"
            elif d < 0 and p < 0.05:
                v = f"**採らない**: {track} は全部入り({best})が有意に上"
            else:
                v = f"**採らない**: 最強の全部入り({best})と有意な差なし(全部入りの本命 1 本にまとめる)"
            out += ["", f"判定({track}): {v}(事前に決めた読み方)" + ("(★ 全部入りが揃っていない)" if miss else ""), ""]
    return out + [""]


def cmp_main_by_track(dirs, gen="r2eb"):
    """★ 09/30 本命どうしをトラックごとに比べる(特化が採られて r2t1eb / r2t2eb を回したとき)。トラックのスコアで全部入りの本命 r2eb と対応比較。
    どちらを出すかは数字を見て決める(ここでは判定しない。公式 tier1 の行は上の表)。"""
    out = []
    for spec, track in (("r2t1eb", "T1"), ("r2t2eb", "T2")):
        if not any(k.startswith(spec + "_") for k in dirs):
            continue
        if not out:
            out = ["## 本命どうしのトラック別の比べ方: 特化の続き vs 全部入り r2eb(トラックのスコア。提出はこれと公式 tier1 を見て決める)", ""]
        line, _ = track_line(dirs, spec, gen, track)
        out.append(line)
    # ★ 09/30 ユーザーの指示: 本命(と最初の組の全部入り)を R1 の T1/T2 提出と比べる(出すかどうかの最後の比べ方)
    r1 = []
    for leg in ("r2eb", "r2t1eb", "r2t2eb", "r2main", "r2no90", "r2nohr", "r2mode"):
        for track in TRACKS:
            if leg == "r2t1eb" and track == "T2" or leg == "r2t2eb" and track == "T1":
                continue
            if track_cmp(dirs, leg, "r1sub", track):
                r1.append(track_line(dirs, leg, "r1sub", track)[0])
    if r1:
        out += ["", "## R1 の T1/T2 提出(r1sub = f5rep 27k)との比較(トラックのスコア。R1 は別の機械で測った。R2 は rb 入りで楽観側)", ""] + r1
    return out + ([""] if out else [])


if __name__ == "__main__":
    main()
