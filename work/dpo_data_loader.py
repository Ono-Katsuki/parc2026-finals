#!/usr/bin/env python3
"""収集した npz から DPO の選好ペアを作る。

`collect_dpo.py` が保存した形式を読み、**採点式で順序付けて**ペアにする。

    score = success × (1 − collision) × 滑らかさ

成否の二値だと「全部成功」「全部失敗」のタスクからペアが取れない（42 タスク中 21 が該当）。
採点式で順序付けると 229 組 → 937 組、使えるタスクが 21 → 36 に増える。

**成功エピソード同士の比較なら逆因果が生じない。**
「失敗すると往復して軌道が荒れる」交絡は、全部成功している集合の中では起きない。
"""
from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _decode_all(arr) -> list[np.ndarray]:
    from PIL import Image
    # ★ 09/29: 人手再生(replay_fast など)は dtype=object(1 要素 = 1 フレームの JPEG)。.tobytes() はポインタ値になる
    if getattr(arr, "dtype", None) == object:
        return [np.asarray(Image.open(io.BytesIO(bytes(x)))) for x in arr]
    raw = arr.tobytes()
    out, off = [], 0
    while off < len(raw):
        n = int.from_bytes(raw[off:off + 4], "little"); off += 4
        out.append(np.asarray(Image.open(io.BytesIO(raw[off:off + n])))); off += n
    return out


def _decode_one(arr, index: int) -> np.ndarray:
    """長さ前置きのバイト列を index までスキップし、その 1 枚だけ復号する。"""
    from PIL import Image
    if getattr(arr, "dtype", None) == object:   # ★ 09/29: 人手再生の形式(_decode_all 参照)
        return np.asarray(Image.open(io.BytesIO(bytes(arr[index]))))
    raw = arr.tobytes()
    off = 0
    for _ in range(index):
        n = int.from_bytes(raw[off:off + 4], "little")
        off += 4 + n
    n = int.from_bytes(raw[off:off + 4], "little")
    return np.asarray(Image.open(io.BytesIO(raw[off + 4:off + 4 + n])))


@dataclass
class Episode:
    task: str
    instruction: str
    category: str
    seed: int
    success: bool
    collided: bool
    sparc: float
    jerk: float
    path_len: float
    file: Path
    idx: int                      # npz 内の何本目か
    steps: int
    round: int = 1                # 収集回。1=広く浅い(seed 42-49) / 2=深掘り(seed 50-57)
    kick_steps: tuple = ()        # 蹴り(外力)が掛かっていた step。学習では窓のフレームを除外する(2026-09-26)
    stride: int = 0               # 収集チャンク長(境界の周期)。0 = 呼び出し側の既定を使う。配合(GROUPS.json)から入る(2026-09-29)

    def score(self) -> float:
        """採点式に対応させる。滑らかさは |SPARC| が小さいほど良い。"""
        if not self.success or self.collided:
            return 0.0
        return 1.0 / (1.0 + abs(self.sparc))

    def load(self) -> dict:
        """全フレームを展開する。分析用。学習では load_step() を使うこと。"""
        d = np.load(self.file, allow_pickle=True)
        return {"front": _decode_all(d[f"front_{self.idx}"]),
                "wrist": _decode_all(d[f"wrist_{self.idx}"]),
                "state": d[f"state_{self.idx}"],
                "action": d[f"action_{self.idx}"]}

    def load_step(self, si: int) -> dict:
        """1 ステップぶんだけ取り出す。

        学習では 1 step につき 1 フレームしか使わないのに、load() は 230 枚全部を
        JPEG デコードしていた（36 秒/step の主因）。オフセットだけ辿って
        目的の 1 枚だけ復号する。
        """
        # ★ 10/02 人手再生(replay_fast など)の画像は dtype=object。allow_pickle=False だと box の π ベンチが
        #   「Object arrays cannot be loaded」で落ちた(09/29 の修正は復号側だけで、読み込みが通っていなかった)。読むのは自前のデータだけ
        d = np.load(self.file, allow_pickle=True)
        st = d[f"state_{self.idx}"]
        ac = d[f"action_{self.idx}"]
        si = min(si, len(st) - 1)
        return {"front": _decode_one(d[f"front_{self.idx}"], si),
                "wrist": _decode_one(d[f"wrist_{self.idx}"], si),
                "state": st[si],
                "action": ac[si:si + 50],
                "n_steps": len(st)}


_ROUND_RE = re.compile(r"_d(\d+)$")


def _round_of(f: Path, meta: dict) -> int:
    """収集回を決める。

    深掘り収集は `PARC_SUFFIX=_d2` を付けて別ファイルに書くので、同じ task_id が
    複数ファイルに散る。**どの回のデータかを後から分けられるようにする**ため、
    meta に `round` があればそれを、無ければファイル名の接尾辞から拾う
    （最初の広く浅い収集は meta に round を持たないので、この後方互換が要る）。
    """
    if "round" in meta:
        return int(meta["round"])
    m = _ROUND_RE.search(f.stem)
    return int(m.group(1)) if m else 1


_INSTR_FIX: dict | None = None


def _instr_fix() -> dict:
    """★ 10/20 PARC_INSTR_FIX=<json>(切れた指示文 → 直した指示文、work/evalcfg/r3_instr_fix.json)を指定したときだけ差し替える。
    gen_t3_bench が "the yellow and white mug" を "the yellow" と切っていた(R2 の T3 プール 164 本、言い換えの写し・s3 込み)。既定は無効。"""
    global _INSTR_FIX
    if _INSTR_FIX is None:
        p = os.environ.get("PARC_INSTR_FIX", "")
        _INSTR_FIX = json.loads(Path(p).read_text()) if p else {}
    return _INSTR_FIX


def load_episodes(data_dir: Path) -> list[Episode]:
    eps: list[Episode] = []
    fix = _instr_fix(); n_fix = 0
    for f in sorted(data_dir.glob("*.npz")):
        if f.name.endswith(".objpos.npz"):   # ★ 10/02 物の位置の注釈の別ファイル(エピソードではない)
            continue
        m = json.loads(str(np.load(f)["meta"]))
        rd = _round_of(f, m)
        if m["instruction"] in fix:
            m["instruction"] = fix[m["instruction"]]; n_fix += 1
        for i, e in enumerate(m["episodes"]):
            eps.append(Episode(
                task=m["task_id"], instruction=m["instruction"], category=m["category"],
                seed=e.get("seed", e.get("src_ep", i)), success=e["success"], collided=e["collided"],   # ★ 10/02 lang_swap v2 は seed 欄なし
                sparc=e.get("sparc", float("nan")), jerk=e.get("jerk", float("nan")),
                path_len=e.get("path_len", float("nan")),
                file=f, idx=i, steps=e["steps"], round=rd,
                kick_steps=tuple(int(x) for x in (e.get("kick_steps") or []))))
    if n_fix:
        print(f"★ PARC_INSTR_FIX: 指示文を {n_fix} ファイルで差し替えた({data_dir})", flush=True)
    return eps


def load_training_episodes(data_dir: Path, default_stride: int = 0) -> list[Episode]:
    """★ 2026-09-29: make_mix の配合ディレクトリ(GROUPS.json + <group>/SELECT.json)も読めるようにする。
    配合なら SELECT.json で選ばれた (file, idx) だけを多重度ぶん並べ、グループの stride を Episode.stride に入れる
    (π産 10 / OFT産 8 / 人手 10)。OFT 産を一律 stride 10 で引くと境界がずれ、体系的に遅れた方策を学ぶ。
    平らなプールなら従来どおり全部読み、stride は default_stride。"""
    gpath = data_dir / "GROUPS.json"
    if not gpath.is_file():
        eps = load_episodes(data_dir)
        for e in eps:
            e.stride = default_stride
        return eps
    groups = json.loads(gpath.read_text())
    out: list[Episode] = []
    for g, st in groups.items():
        gd = data_dir / g
        sel_p = gd / "SELECT.json"
        sel = json.loads(sel_p.read_text()) if sel_p.is_file() else None
        for e in load_episodes(gd):
            if sel is not None:
                mult = sel.get(e.file.name, {}).get(str(e.idx), 0)
                if not mult:
                    continue
            else:
                mult = 1
            e.stride = int(st)
            out.extend([e] * int(mult))
    return out


def align_step(eps: list[Episode], win_i: int, lose_i: int, si: int) -> int:
    """勝ちエピソードのステップ si に対し、負けエピソードで**最も状態が近い**ステップを返す。

    DPO は「同じ状況で、こちらの行動を好め」を学ぶ手法なので、比較する 2 本は
    同じ状況にいなければならない。独立にランダムな step を引くと eef 距離の中央値が
    **17.3cm** 離れ、まったく別の場面を比べることになる（実測）。
    最近傍で対応づけると **1.4cm** まで縮む。

    同一タスク・同一初期状態から出ているので軌道は近い場所を通るが、**時刻はずれる**
    （step 0 で 0.3〜2.9cm、中盤で最大 24cm、終盤で戻る）。時刻ではなく状態で揃える。
    """
    w = np.load(eps[win_i].file, allow_pickle=True)[f"state_{eps[win_i].idx}"][:, :3]
    l = np.load(eps[lose_i].file, allow_pickle=True)[f"state_{eps[lose_i].idx}"][:, :3]
    si = min(si, len(w) - 1)
    return int(np.argmin(np.linalg.norm(l - w[si], axis=1)))


def build_pairs(eps: list[Episode], min_gap: float = 1e-9
                ) -> list[tuple[int, int]]:
    """(勝ち idx, 負け idx) の組を返す。同一タスク内でスコアに差があるものだけ。"""
    by_task: dict[str, list[int]] = {}
    for i, e in enumerate(eps):
        by_task.setdefault(e.task, []).append(i)
    pairs: list[tuple[int, int]] = []
    for idxs in by_task.values():
        for a in idxs:
            for b in idxs:
                if a == b:
                    continue
                if eps[a].score() - eps[b].score() > min_gap:
                    pairs.append((a, b))
    return pairs


if __name__ == "__main__":
    import collections
    R = Path(__file__).resolve().parent
    eps = load_episodes(R / "dpo_data")
    pairs = build_pairs(eps)
    print(f"エピソード {len(eps)} / タスク {len(set(e.task for e in eps))}")
    print(f"  成功 {sum(e.success for e in eps)} / 衝突 {sum(e.collided for e in eps)}")
    print(f"選好ペア {len(pairs)} 組  （使えるタスク "
          f"{len(set(eps[a].task for a, _ in pairs))}）")
    kind = collections.Counter(
        ("成功 vs 失敗" if eps[a].success and not eps[b].success else
         "成功 vs 成功" if eps[a].success and eps[b].success else "その他")
        for a, b in pairs)
    for k, v in kind.most_common():
        print(f"    {k}: {v}")
    # 1 本読めるか確認（形が壊れていないか）
    d = eps[0].load()
    print(f"読み込み確認: front {len(d['front'])} 枚 {d['front'][0].shape} / "
          f"action {d['action'].shape} / state {d['state'].shape}")
