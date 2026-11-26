#!/usr/bin/env python3
"""π₀.₅ の成功ロールアウトを OpenVLA-OFT の学習ターゲットに変換する。

## なぜ変換が要るか

`work/dpo_data` に入っているのは **env に実行された行動**（robosuite の [-1,1] 空間、
グリッパは二値で -1=開）。OFT が学習するのは **自分の正規化空間**で、
推論時に `q01/q99 で逆正規化 → normalize_gripper_action → invert_gripper_action`
を通して env の行動になる。**その逆写像を掛けないと教師にならない。**

```
記録 a_env  →  x = 2(a_env - q01)/(q99 - q01) - 1      （0..5 次元）
            →  x = -a_env                              （グリッパ）
```

グリッパは推論時に `sign` で二値化されるため連続値は復元できないが、
逆写像としては一意（u>0.5 ⟺ g_env=-1、q01=0/q99=1 なので x=-g_env）。

## なぜこのデータで速くなるのか

OFT の失敗は 57% が 300 步の時間切れ。対して π₀.₅ の成功軌跡は
**中央値 123 步・最大 293 步**で、全て 300 以内に収まっている。
「時間内に終わる軌跡」だけを教師にできる。

**評価セットとの重複は 0 タスク**（収集時に除外済み）。
"""
from __future__ import annotations

import io
import json
import os
import math
import struct
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
KIT = R.parent
CHUNK = 8
# 収集時のチャンク長。π₀.₅ は 10、OFT は 8。これで割った位置だけが
# 「その観測から予測された行動」を持つ。0 なら全フレーム（従来の壊れた挙動）。
CHUNK_STRIDE = int(os.environ.get("PARC_CHUNK_STRIDE", "10"))


def quat2axisangle(quat):
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def load_norm(unnorm_key: str = "libero_10"):
    """4 suite とも統計は同一（実測で確認済み）なので既定 1 つで足りる。

    重みの場所は手元（oft/model）と A100（~/oft_model）で違うので環境変数で差し替える。
    """
    import os
    m = Path(os.environ.get("PARC_OFT_MODEL", str(R / "model")))
    d = json.load(open(m / "dataset_statistics.json"))[unnorm_key]
    a, p = d["action"], d["proprio"]
    return (np.array(a["q01"]), np.array(a["q99"]),
            np.array(p["q01"]), np.array(p["q99"]))


def action_env_to_oft(a_env: np.ndarray, alo: np.ndarray, ahi: np.ndarray) -> np.ndarray:
    """env に実行された行動 → OFT の学習ターゲット（推論の逆写像）。"""
    a = np.asarray(a_env, dtype=np.float64).reshape(-1, 7).copy()
    x = np.empty_like(a)
    x[:, :6] = 2 * (a[:, :6] - alo[:6]) / (ahi[:6] - alo[:6] + 1e-8) - 1
    # ★ グリッパは **逆正規化を通らない**。dataset_statistics の action mask が
    #   [True×6, False] で、modeling_prismatic の _unnormalize_actions は
    #   `np.where(mask, unnorm, normalized)` なので **モデル出力 u がそのまま**通る。
    #   その後 g_env = -sign(2u-1)。したがって正しい逆写像は u = (1-g_env)/2 ∈ [0,1]。
    #
    #   当初 x = -g_env（∈[-1,1]）としていたが、符号の復号は偶然合うだけで
    #   **ベースの学習分布 {0,1}（RLDS 規約）から外れた教師**になっていた。
    #   close の教師誤差が |0-(-1)|=1 と他次元（≪1）より一桁大きく、
    #   **L1 損失がグリッパに支配されていた。**
    x[:, 6] = (1.0 - np.clip(a[:, 6], -1.0, 1.0)) / 2.0
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def action_oft_to_env(x: np.ndarray, alo: np.ndarray, ahi: np.ndarray) -> np.ndarray:
    """OFT の出力 → env の行動（oft_server.py と同じ順序）。往復検証用。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 7)
    a = 0.5 * (x + 1) * (ahi - alo + 1e-8) + alo
    # ★ mask=False の第6次元は逆正規化を通らない。x をそのまま使う。
    #   ここを unnorm 込みで書いていたため、往復検証がグリッパについて
    #   何も保証していなかった（実物と違う写像どうしの往復だった）。
    out = a.copy()
    out[:, 6] = -np.sign(2.0 * x[:, 6] - 1.0)
    return out


def proprio_env_to_oft(state: np.ndarray, plo: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """npz の state [pos3, quat4, grip2] → OFT の proprio（q01/q99 正規化）。

    ★ π₀.₅ は quat[:3] を使うが OFT は quat2axisangle。ここを間違えると静かに壊れる。
    """
    st = np.asarray(state, dtype=np.float64).reshape(-1)
    p = np.concatenate([st[:3], quat2axisangle(st[3:7]), st[7:9]])
    return np.clip(2 * (p - plo) / (phi - plo + 1e-8) - 1, -1, 1).astype(np.float32)


def jpeg_list(arr) -> list[bytes]:
    """★ 09/29: npz の画像列を JPEG の列にする。2 形式ある:
      * 収集器(collect_dpo / lp_to_npz など): uint8 の塊 =「4 バイトの長さ + JPEG」の連結
      * 人手再生(replay_fast / replay_human / reverse_harvest / servo_teacher): dtype=object の配列(1 要素 = 1 フレームの JPEG)
    object 配列に .tobytes() を掛けるとポインタ値のバイト列になり、split_jpegs は例外を出さずに空を返す。
    その結果、人手再生のエピソードは「成功 N 本 / 0 フレーム」として黙って学習から消えていた。"""
    a = np.asarray(arr)
    if a.dtype == object:
        return [bytes(x) for x in a]
    return split_jpegs(a.tobytes())


def split_jpegs(buf: bytes) -> list[bytes]:
    """npz には「4バイトの長さ + JPEG」が連結して入っている。"""
    out, i = [], 0
    while i + 4 <= len(buf):
        n = struct.unpack("<I", buf[i:i + 4])[0]
        if n <= 0 or i + 4 + n > len(buf):
            break
        out.append(buf[i + 4:i + 4 + n])
        i += 4 + n
    return out


def select_episodes(eps, meta: dict, damp_suites=("libero_10",), damp=0.5,
                    boost_cat=None, boost=2.5):
    """★ 何を教え、何を教えないかを実測に基づいて決める。

    共通28タスクでの実測（OFT 双方向 対 π₀.₅+AUTOFIX）:
    ```
      Robot Initial States  20% 対 57%   ← 差の全てがここ。教える
      Camera Viewpoints     68% 対 75%
      Background Textures   68% 対 65%   互角
      libero_10（suite）    67% 対 37%   ← OFT の方が強い。**教えない**
    ```
    π₀.₅ の軌跡を一律に模倣すると **OFT が既に勝っている領域まで引き下げる**。
    苦手だけ借りて、強みは触らないのが狙い。

    ★ ただし libero_10 を**完全に除外はしない**（`damp=0.5` で半分残す）。
      得意領域を一度も見せないと、そこが漂流して劣化する（継続学習でリハーサルを
      入れるのと同じ理由）。残すのは成功軌跡＝300 步以内に解けた実例なので、
      「遅い解き方を教える」害は限定的で、忘却を防ぐ利得の方が大きいと判断した。

    `boost` / `damp` は重複追加・間引きで実現する（サンプラを複雑にしない）。
    """
    # ★ 2026-08-12 方針変更。Robot Initial States 狙いは捨てた。
    #   LIBERO-plus の著者自身が **2万本超の摂動デモ・8×A100・100K steps** で
    #   追加学習しても Robot は +8.6pt の 30.3 止まり（arXiv:2510.13626）。
    #   摂動データに qpos の摂動が入っていないためとみられる。
    #   我々が 340 本で埋めようとしたのは、著者が 2 万本で埋められなかった場所。
    #
    #   代わりに著者が成果を出した経路に寄せる:
    #     Camera +37.2pt / Sensor Noise +10.7pt / Objects Layout +8.9pt
    #   これは我々の SmolVLA 実測（学習データだけ変えて 7.5%→35%）とも整合する。
    # ★ PARC_BOOST_CAT="Robot Initial States:4,Camera Viewpoints:2" でカテゴリ別倍率を
    #   上書きできる（T2特化学習用）。無指定なら従来既定のまま＝挙動不変。
    _bc = os.environ.get("PARC_BOOST_CAT", "")
    _mult = None
    if _bc:
        _mult = {}
        for tok in _bc.split(","):
            k, _, v = tok.partition(":")
            _mult[k.strip()] = int(v) if v else int(boost)
        boost_cat = tuple(_mult.keys())
    boost_cat = boost_cat or ("Camera Viewpoints", "Sensor Noise", "Objects Layout")
    kept, damped = [], 0
    for i, e in enumerate(eps):
        m = meta.get(e.task, {})
        if m.get("suite") in damp_suites:
            # 決定的に間引く（seed に依存させない）
            if (i % max(1, round(1 / damp))) != 0:
                damped += 1
                continue
        if _mult is not None:
            n = _mult.get(m.get("category"), 1)
        else:
            n = int(boost) if m.get("category") in boost_cat else 1
        kept += [e] * n
    from collections import Counter
    c = Counter(meta.get(e.task, {}).get("category", "?") for e in kept)
    s = Counter(meta.get(e.task, {}).get("suite", "?") for e in kept)
    print(f"配合: {len(kept)} 本（{damp_suites} を {damp} 倍に間引き: {damped} 本減）",
          flush=True)
    print(f"    suite: {dict(s)}", flush=True)
    for k, v in c.most_common():
        print(f"    {k:<24}{v:>5} 本  {v/len(kept):>5.0%}", flush=True)
    return kept


def curate_episodes(eps, meta: dict | None, frac: float = 0.5):
    """★ 教師軌跡を**採点式の指標そのもの**で選抜する。

    動機は 2026-08-13 の実測。1 ラン（2,000 step × batch 1）が引くのは
    プール 18,819 のうち **2,000 本 = 10% だけ**で、しかも v4 / v5 / v6 は
    **質を一切見ずに一様抽出**している。実際 v4 と v6 の引きを 4 指標で比較すると
    KS 検定で p = 0.24〜0.96、裾も差 1.2pt 以内で**完全に区別できなかった**。
    つまり「良い教師を引く」というレバーを我々はまだ一度も引いていない。

    採点式は
        Total = success × (1 − collision) × (w1·time + w2·jerk + w3·SPARC + w4·traj + w5·rot)
    なので、**滑らかさは成功率と同格の因子**。教師を滑らかさで選ぶのは
    採点式に直接合わせにいく操作で、`work/total_proxy.py` の代理指標と
    同じ 4 指標（rotation は収集していないので除く）を使って揃える。

    ★ 層は **タスク単位**で切る。
      2026-08-13 に (category, suite) で切って失敗した。カテゴリ比・suite 比は
      保存されたが、**あるタスクのエピソードが揃って jerky だとそのタスクが丸ごと
      教師から消え、125 → 95 タスクに落ちた**（in-dist 評価 20 タスクのうち 5 つが
      教師から消え、比較が不公平になった）。
      タスクごとに上位 frac を採れば **全タスクが残り**、各タスクは単一の
      category / suite に属するので **配合比も自動的に保存される**。
      「教師の質を上げる」以外の因子が混入しない、唯一の切り方。

    ★ 順位で合成する理由。4 指標はスケールが違い（步数 ~140、jerk ~626、
      |SPARC| ~2.4、経路長 ~1.1）、生値の平均を採ると jerk だけで決まる。
      層内パーセンタイルに直してから平均する。

    ★ 呼ぶ順序。**select_episodes より前**に呼ぶこと。select_episodes は
      boost カテゴリを複製するので、後ろに置くと複製の片割れだけが落ちて
      配合が壊れる。
    """
    import numpy as np
    from collections import Counter, defaultdict

    strata: dict = defaultdict(list)
    for i, e in enumerate(eps):
        strata[e.task].append(i)

    keep: list[int] = []
    for _k, idxs in sorted(strata.items(), key=lambda kv: str(kv[0])):
        # 4 指標すべて「小さいほど良い」向きに揃える（|SPARC| は小さいほど滑らか）
        M = np.array([[eps[i].steps, abs(eps[i].sparc), eps[i].jerk, eps[i].path_len]
                      for i in idxs], dtype=float)
        rank = np.zeros(len(idxs))
        for c in range(M.shape[1]):
            order = M[:, c].argsort(kind="stable")
            pr = np.empty(len(idxs), dtype=float)
            pr[order] = np.arange(len(idxs), dtype=float)
            rank += pr / max(len(idxs) - 1, 1)
        n = max(1, int(round(len(idxs) * frac)))
        keep += [idxs[j] for j in rank.argsort(kind="stable")[:n]]

    keep.sort()                      # 元の順序を保つ（抽出列の再現性のため）
    out = [eps[i] for i in keep]
    before = np.array([[e.steps, abs(e.sparc), e.jerk, e.path_len] for e in eps], float)
    after = np.array([[e.steps, abs(e.sparc), e.jerk, e.path_len] for e in out], float)
    n_task_lost = len(strata) - len({e.task for e in out})
    print(f"★ 教師を選抜: {len(eps)} → {len(out)} 本（タスク {len(strata)} 個で上位 {frac:.0%}）",
          flush=True)
    # ★ 全タスクが残ることは設計上の要請。破れたら黙って別因子が混入している
    assert n_task_lost == 0, f"タスクが {n_task_lost} 個消えた。層の切り方が誤っている"
    for c, lbl in enumerate(("步数", "|SPARC|", "jerk", "経路長")):
        print(f"    {lbl:<10}{before[:, c].mean():>10.3f} → {after[:, c].mean():>10.3f}",
              flush=True)
    cc = Counter((meta or {}).get(e.task, {}).get("category", "?") for e in out)
    print(f"    選抜後カテゴリ: {dict(cc.most_common())}", flush=True)
    return out


def iter_dagger(npz_dir: Path, max_eps: int | None = None,
                only_failed: bool = False):
    """DAgger 貼り替えプール（work/pool_dagger）を読む。

    プール形式（state_N / action_N）と**別のスキーマ**:
        tstate_N  (n_boundary, 9)     境界フレームの proprio
        taction_N (n_boundary, 8, 7)  その観測に対する **教師 π₀.₅ の 8 步チャンク**
        tidx_N    (n_boundary,)       jpeg ストリーム中の位置

    ★ 境界抽出は収集時に済んでいるので `PARC_CHUNK_STRIDE` は使わない。
      「新しい観測に古い行動を答えさせる」ずれは構造上발生しない。
    ★ 末尾のパディングも無い（教師は常に 8 步を予測する）ので n_real は常に 8。
    ★ **OFT が失敗したエピソードを捨てない**。生徒が失敗する場面で教師の行動を
      与えるのが DAgger の要点で、成功分だけ使うと通常の蒸留に退化する
      （実測: 3,128 エピソード中 1,369＝44% が OFT 失敗）。
    """
    alo, ahi, plo, phi = load_norm()
    files = sorted(Path(npz_dir).glob("*.npz"))
    n_ep = n_fr = 0
    for f in files:
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        for i, e in enumerate(m["episodes"]):
            if f"tstate_{i}" not in d.files:
                continue
            if only_failed and e.get("oft_success", False):
                continue
            if max_eps and n_ep >= max_eps:
                break
            fr = jpeg_list(d[f"front_{i}"])
            wr = jpeg_list(d[f"wrist_{i}"])
            ts = np.asarray(d[f"tstate_{i}"])
            ta = np.asarray(d[f"taction_{i}"])
            ti = np.asarray(d[f"tidx_{i}"])
            n_ep += 1
            for j, t in enumerate(ti):
                t = int(min(t, len(fr) - 1, len(wr) - 1))
                yield (fr[t], wr[t],
                       proprio_env_to_oft(ts[j], plo, phi),
                       action_env_to_oft(ta[j], alo, ahi),
                       m["instruction"], CHUNK)
                n_fr += 1
    print(f"DAgger {n_ep} エピソード / {n_fr} フレーム", flush=True)


def is_dagger_dir(npz_dir: Path) -> bool:
    fs = sorted(Path(npz_dir).glob("*.npz"))
    if not fs:
        return False
    return "tstate_0" in np.load(fs[0], allow_pickle=True).files


def iter_samples(npz_dir: Path, max_eps: int | None = None, meta: dict | None = None,
                 curate_frac: float | None = None):
    """成功エピソードだけを (front_jpeg, wrist_jpeg, proprio, action_chunk, 指示文) で返す。

    `meta`（task_id → {suite, category}）を渡すと `select_episodes` で配合を掛ける。
    """
    sys.path.insert(0, str(KIT / "work"))
    from dpo_data_loader import load_episodes
    alo, ahi, plo, phi = load_norm()
    _all_eps = load_episodes(npz_dir)
    eps = [e for e in _all_eps if e.success]
    # ★ 10/06 遅い成功を外す(ユーザーの指示、feedback-no-data-compromise の「250 step 超の遅いデモは使わない」)。
    #   PARC_MAX_STEPS を設定したときだけ(既定 0 = 無効、他のレッグの挙動は変えない)。先生の手本は meta の steps = 先生の部分の長さ
    _mx = int(os.environ.get("PARC_MAX_STEPS", "0") or 0)
    if _mx > 0:
        # ★ 10/06(ユーザーの指示): 一律 250 は電子レンジのマグ(R1 の成功の 90% が 250 超)を消す。
        #   PARC_MAX_STEPS_REL を設定すると、上限 = max(PARC_MAX_STEPS, REL × 同じ基タスクの成功の step の中央値)(このグループの中で)
        import re as _re
        _rel = float(os.environ.get("PARC_MAX_STEPS_REL", "0") or 0)
        _vw = _re.compile(r"_view_.*$|_add_\d+$|_level\d.*$|_table_\d+$|_language_\d+$|_light_.*$|_tb_\d+$|_noise_\d+$")
        _base = lambda tid: _vw.sub("", str(tid))
        _cap = {}
        if _rel > 0:
            _by = {}
            for e in eps:
                _by.setdefault(_base(getattr(e, "task", "")), []).append(int(getattr(e, "steps", 0) or 0))
            _cap = {b: max(_mx, int(_rel * float(np.median(v)))) for b, v in _by.items() if len(v) >= 5}
        _n0 = len(eps); eps = [e for e in eps if int(getattr(e, "steps", 0) or 0) <= _cap.get(_base(getattr(e, "task", "")), _mx)]
        print(f"★ PARC_MAX_STEPS={_mx}(REL {_rel}): 遅い成功 {_n0 - len(eps)} / {_n0} 本を外した({npz_dir})", flush=True)
    # ★ 難易度の配合（PARC_DIFF_BOOST="4:2,5:2" → 難易度4,5 を 2 倍に重複追加）。
    #   LIBERO-plus 全タスクに難易度 1〜5 があり、成功率と単調（1: 74.8% → 5: 44.6%）。
    #   これまで一度も配合の軸に使っていなかった。教師側の掃引（fix_diff45）では
    #   無風だったが、生徒側は未検証なので変数として持てるようにしておく。既定は無効。
    db = os.environ.get("PARC_DIFF_BOOST", "")
    if db:
        import csv as _csv
        lab = {r["task_id"]: r.get("difficulty_level", "")
               for r in _csv.DictReader(open(KIT / "work/pool_labels.csv"))}
        mult = {k: int(v) for k, v in (t.split(":") for t in db.split(",") if ":" in t)}
        eps = [e for e in eps for _ in range(mult.get(lab.get(e.task, ""), 1))]
        from collections import Counter
        c = Counter(lab.get(e.task, "?") for e in eps)
        print(f"難易度配合 {db}: {len(eps)} 本 {dict(sorted(c.items()))}", flush=True)
    # ★ bal レグ（oft_gpu/make_mix.py --leg bal）: ディレクトリに SELECT.json
    #   （{file名: {episode_idx: 多重度}}）があれば **その本数・多重度だけ**を使う。
    #   配合（カテゴリ均等・基タスク上限・jerk 選抜・複製重み）は make_mix 側で確定済みなので、
    #   curate_episodes / select_episodes（間引き・boost）は掛けない。
    #   SELECT.json が無い既存レグの挙動は変わらない。
    sel_path = Path(npz_dir) / "SELECT.json"
    if sel_path.is_file():
        sel = json.load(open(sel_path))
        chosen = []
        for e in eps:
            n = int(sel.get(Path(e.file).name, {}).get(str(e.idx), 0))
            chosen += [e] * n
        from collections import Counter as _C
        c = _C(meta.get(e.task, {}).get("category", "?") for e in chosen) if meta else {}
        print(f"★ SELECT.json: 成功 {len(eps)} 本のうち {len({id(e) for e in chosen})} 本を選抜、"
              f"複製込み {len(chosen)} 本（curate/select_episodes は掛けない） {dict(c)}", flush=True)
        eps = chosen
    else:
        if curate_frac and 0 < curate_frac < 1:
            eps = curate_episodes(eps, meta, curate_frac)
        if meta:
            eps = select_episodes(eps, meta)
    if max_eps:
        eps = eps[:max_eps]
    n_frames = 0
    for e in eps:
        d = np.load(e.file, allow_pickle=True)
        i = e.idx
        fr = jpeg_list(d[f"front_{i}"])
        wr = jpeg_list(d[f"wrist_{i}"])
        st = np.asarray(d[f"state_{i}"])
        ac = np.asarray(d[f"action_{i}"])
        T = min(len(fr), len(wr), len(st), len(ac))
        # ★ 10/02 物の位置の注釈(ユーザーの指示)。objpos_i(T×物×3、世界座標)があれば
        #   フレームごとに「手先から見た各物の位置」を 7 番目の要素で渡す(学習側の補助課題 --aux-weight が使う。無いデータは従来どおり 6 要素)
        aux_ep = None
        _sc = Path(str(e.file)[:-4] + ".objpos.npz")
        if f"objpos_{i}" not in d.files and _sc.exists():
            # ★ 10/02 収集ログの注釈は別ファイル(work/annotate_replay.py が行動列を流し直して付けた。記録と一致したエピソードだけ使う)
            try:
                _z = np.load(_sc, allow_pickle=True); _m = json.loads(str(_z["meta"]))
                _e = _m["episodes"][i] if i < len(_m["episodes"]) else {}
                if _e.get("ok") and f"objpos_{i}" in _z.files:
                    _names = tuple(_m["objnames"])
                    aux_ep = (np.asarray(_z[f"objpos_{i}"], np.float32), _names,
                              _names.index(_m["target_obj"]) if _m.get("target_obj") in _names else -1,
                              _names.index(_m["dest_obj"]) if _m.get("dest_obj") in _names else -1,
                              tuple(_m.get("objkinds") or ["o"] * len(_names)))
                    T = min(T, len(aux_ep[0]))
            except Exception as _ex:
                aux_ep = None
                if not globals().get("_AUX_WARNED"):
                    globals()["_AUX_WARNED"] = True
                    print(f"★ 注釈の別ファイルを読めない: {_sc.name} {type(_ex).__name__}: {str(_ex)[:60]}", flush=True)
        if aux_ep is None and f"objpos_{i}" in d.files:
            try:
                _m = json.loads(str(d["meta"]))
                _names = tuple(_m["objnames"])
                aux_ep = (np.asarray(d[f"objpos_{i}"], np.float32), _names,
                          _names.index(_m["target_obj"]) if _m.get("target_obj") in _names else -1,
                          _names.index(_m["dest_obj"]) if _m.get("dest_obj") in _names else -1,
                          tuple(_m.get("objkinds") or ["o"] * len(_names)), bool(_m.get("aux_only")))
                T = min(T, len(aux_ep[0]))
            except Exception as _ex:
                aux_ep = None
                if not globals().get("_AUX_WARNED"):
                    globals()["_AUX_WARNED"] = True
                    print(f"★ 物の位置の注釈を読めない: {Path(e.file).name} {type(_ex).__name__}: {str(_ex)[:60]}", flush=True)
        if len(fr) == 0 or len(wr) == 0:   # ★ 09/29: 画像が読めないエピソードを黙って消さない(形式違いで 0 フレームになった前科)
            globals()["_N_NOIMG"] = globals().get("_N_NOIMG", 0) + 1
            if globals()["_N_NOIMG"] <= 3:
                print(f"★ 画像が 0 枚のエピソード: {Path(e.file).name} ep{i}(front {len(fr)} / wrist {len(wr)} / 行動 {len(ac)})", flush=True)
        # ★★ チャンク境界のフレームだけを使う。
        # 収集時は obs[t0] から CHUNK 步分を予測し、実行しながら毎步 obs を保存している。
        # そのため t0 以外では **行動が古い観測から計算されている**:
        #     (obs[t0],   act[t0])    act は obs[t0] から予測  → 正しい
        #     (obs[t0+3], act[t0+3])  act は obs[t0] から予測  → ずれている
        # 全フレームを使うと「新しい観測を見て古い行動を答えろ」と教えることになり、
        # **体系的に遅れた方策**を学習させる。7 戦 7 敗の共通原因の最有力候補。
        # 過学習テストで学習ループ自体は健全（loss 0.065→0.010）と確認済みなので、
        # 残る疑いは教師データ側にある。
        step = CHUNK_STRIDE if CHUNK_STRIDE > 0 else 1
        if not getattr(iter_samples, "_stride_told", False):
            iter_samples._stride_told = True
            print(f"★ 境界 stride={step} を仮定（π₀.₅産=10 / OFT産=8。"
                  f"違うデータには PARC_CHUNK_STRIDE で必ず指定）", flush=True)
        # ★ kick の窓(外力で腕が動いている step ±1)を含むチャンクは学習から外す(2026-09-26、ユーザーの指示)。
        #   窓の中は「行動が観測の変化を生んでいない」フレームで、教えると行動と結果の対応が壊れる。窓の後の復帰は残す(RIS と同じずれの帯)。
        bad = set()
        if os.environ.get("PARC_MASK_KICK", "1") != "0" and getattr(e, "kick_steps", ()):
            for k in e.kick_steps:
                bad.update((k - 1, k, k + 1))
        for t in range(0, T, step):
            if bad and any((t + k) in bad for k in range(CHUNK)):
                n_masked = globals().get("_N_MASKED", 0) + 1; globals()["_N_MASKED"] = n_masked
                continue
            # 末尾は最後の行動を繰り返して 8 步に揃える（学習側のパディングと同じ）
            idx = [min(t + k, T - 1) for k in range(CHUNK)]
            # ★ 実データの本数。これより後ろは「最後の行動の繰り返し」＝合成値。
            #   実測 2.43% と小さいが、学習側で損失から外せるように本数を渡す
            #   （π₀.₅ SFT は 18.6% あり、マスクは正しい修正と確認済み）。
            n_real = min(T - t, CHUNK)
            if aux_ep is not None:
                # 手先(state の xyz、世界座標)から見た各物の位置。float16 で持つ(1 サンプル数十バイト)
                rel = (aux_ep[0][t] - np.asarray(st[t][:3], np.float32)[None, :]).astype(np.float16)
                yield (fr[t], wr[t],
                       proprio_env_to_oft(st[t], plo, phi),
                       action_env_to_oft(ac[idx], alo, ahi),
                       e.instruction, n_real, (rel, aux_ep[1], aux_ep[2], aux_ep[3],
                                               (len(aux_ep) > 5 and aux_ep[5], -1, -1), aux_ep[4]))   # aux_only のファイルは補助課題だけ
                globals()["_N_AUX"] = globals().get("_N_AUX", 0) + 1
            else:
                yield (fr[t], wr[t],
                       proprio_env_to_oft(st[t], plo, phi),
                       action_env_to_oft(ac[idx], alo, ahi),
                       e.instruction,          # ★ プロンプトに要る
                       n_real)
            n_frames += 1
    print(f"成功 {len(eps)} エピソード / {n_frames} フレーム", flush=True)
    # ★ 10/02 ② 「このまま進むと当たる」(ユーザーの指示): PARC_AUX_FAIL=1 のとき、
    #   接触で失敗したエピソード(注釈の別ファイルで流し直しが記録と一致し t_contact がある)の接触までのフレームを「補助課題だけ」のサンプルで足す
    #   (行動の損失は掛けない = 失敗をまねない)。7 番目の要素の末尾 (True, 接触までの step 数, 当たった物の番号)
    if os.environ.get("PARC_AUX_FAIL", "0") == "1":
        n_fail = n_ff = 0
        step = CHUNK_STRIDE if CHUNK_STRIDE > 0 else 1
        for e in _all_eps:
            if e.success or not e.collided:
                continue
            _sc = Path(str(e.file)[:-4] + ".objpos.npz")
            if not _sc.exists():
                continue
            try:
                _z = np.load(_sc, allow_pickle=True); _m = json.loads(str(_z["meta"]))
                _e = _m["episodes"][e.idx] if e.idx < len(_m["episodes"]) else {}
                tc = int(_e.get("t_contact", -1))
                if not _e.get("ok") or tc < 0 or f"objpos_{e.idx}" not in _z.files:
                    continue
                _names = tuple(_m["objnames"]); op = np.asarray(_z[f"objpos_{e.idx}"], np.float32)
                ci = _names.index(_e["contact_obj"]) if _e.get("contact_obj") in _names else -1
                if ci < 0:
                    continue
                # ★ 腕が当てた接触だけ(接触の瞬間に手先がその物から 15cm 以内)。物理で勝手に動いた接触(追加物が落ち着いていない等)は教えない
                _ed = _e.get("ee_dist")
                if _ed is None:
                    _st0 = np.asarray(np.load(e.file, allow_pickle=True)[f"state_{e.idx}"])
                    _ed = float(np.linalg.norm(np.asarray(_z[f"objpos_{e.idx}"], np.float32)[min(tc, len(_st0) - 1), ci] - _st0[min(tc, len(_st0) - 1), :3]))
                if _ed > 0.15:
                    continue
                ti = _names.index(_m["target_obj"]) if _m.get("target_obj") in _names else -1
                di = _names.index(_m["dest_obj"]) if _m.get("dest_obj") in _names else -1
                d = np.load(e.file, allow_pickle=True); i = e.idx
                fr = jpeg_list(d[f"front_{i}"]); wr = jpeg_list(d[f"wrist_{i}"])
                st = np.asarray(d[f"state_{i}"]); ac = np.asarray(d[f"action_{i}"])
                T = min(len(fr), len(wr), len(st), len(ac), len(op), tc + 1)
            except Exception:
                continue
            n_fail += 1
            for t in range(0, T, step):
                idx = [min(t + k, len(ac) - 1) for k in range(CHUNK)]
                rel = (op[t] - np.asarray(st[t][:3], np.float32)[None, :]).astype(np.float16)
                yield (fr[t], wr[t], proprio_env_to_oft(st[t], plo, phi), action_env_to_oft(ac[idx], alo, ahi),
                       e.instruction, min(len(ac) - t, CHUNK), (rel, _names, ti, di, (True, tc - t, ci), tuple(_m.get("objkinds") or ["o"] * len(_names))))
                n_ff += 1
        print(f"★ 補助課題だけの失敗フレーム(接触まで): {n_fail} エピソード / {n_ff} フレーム", flush=True)
    if globals().get("_N_AUX"):
        print(f"★ 物の位置の注釈つきフレーム {globals()['_N_AUX']:,}", flush=True); globals()["_N_AUX"] = 0
    if globals().get("_N_NOIMG"):
        print(f"★★ 画像が読めず 0 フレームになったエピソード {globals()['_N_NOIMG']} 本(形式を確認すること)", flush=True)

    if globals().get("_N_MASKED"):
        print(f"★ kick 窓で除外したチャンク: {globals()['_N_MASKED']:,}", flush=True); globals()["_N_MASKED"] = 0

def _selftest():
    """★ 往復検証。変換 → 逆変換で元の行動に戻らなければ教師が壊れている。"""
    alo, ahi, plo, phi = load_norm()
    rng = np.random.default_rng(0)
    # ★ 一様 [-1,1] で振ってはいけない。OFT の回転レンジは ±0.12〜±0.35 と狭く、
    #   レンジ外はクリップされるので往復が必ず失敗する（最初にこれで誤検知した）。
    #   実データに合わせて q01..q99 の内側で振る。
    a = np.concatenate([
        rng.uniform(alo[:6], ahi[:6], (200, 6)),
        rng.choice([-1.0, 1.0], (200, 1))], axis=1)  # g_env は ±1
    x = action_env_to_oft(a, alo, ahi)
    back = action_oft_to_env(x, alo, ahi)
    d6 = np.abs(back[:, :6] - a[:, :6]).max()
    dg = np.abs(back[:, 6] - a[:, 6]).max()
    print(f"往復誤差  並進/回転 {d6:.2e}  グリッパ {dg:.2e}")
    assert d6 < 1e-5, "並進/回転の逆写像が誤っている"
    assert dg < 1e-9, "グリッパの逆写像が誤っている"
    print("往復検証 OK")
    # 実データがどれだけレンジ外に出るか（クリップされる分は教師にできない）
    import glob
    A = []
    for f in sorted(glob.glob(str(KIT / "work/dpo_data/*.npz")))[:60]:
        d = np.load(f, allow_pickle=True)
        A += [np.asarray(d[k]) for k in d.keys() if k.startswith("action_")]
    X = np.concatenate(A, 0)
    out = (((X[:, :6] < alo[:6]) | (X[:, :6] > ahi[:6])).any(1)).mean()
    print(f"実データ {len(X)} 步のうち レンジ外を含むフレーム {out:.1%}"
          f"（大きいと π₀.₅ の行動を OFT が表現できない）")


if __name__ == "__main__":
    _selftest()
