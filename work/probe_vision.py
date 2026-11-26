#!/usr/bin/env python3
"""劣化が「どこで」壊すかを測り、指標を較正する（MPS / 学習不要 / 費用ゼロ）。

    venv/bin/python work/probe_vision.py --calib     # 較正用の指標を書き出す
    venv/bin/python work/probe_vision.py             # 素の探索（全劣化タイプを一覧）

## 3 つの指標。主指標は「行動の差」

| 指標 | 何を見るか | 位置づけ |
|---|---|---|
| **action_gap** `‖a(clean) − a(劣化)‖` | 端から端まで。劣化が下流に伝わったか | **主指標**。解釈が要らない |
| **patch_sim** | 視覚エンコーダの出力パッチ列の類似度 | 位置情報を保つ。局在の切り分け用 |
| **pool_sim** | プール後 1 本のベクトルの類似度 | 参考。**位置情報が消える**ので弱い |

当初は `pool_sim` だけの設計だったが、**方策が実際に使うのはパッチ列**であり、
プール後が保たれていても物の位置が特定できなくなっている可能性がある。

## 較正モード（--calib）

`work/calib_data/` のロールアウトが**真値の成功率**を与える。
同じ (素タスク, 劣化タイプ, severity) について、
**clean フレームに同じ劣化を合成で掛けて**指標を測り、`calib_metrics.json` に書く。
`analyze_calib.py` が突き合わせて Spearman 相関を出し、**当てられない指標を捨てる。**

clean フレームは同一シーンの成功エピソードから取る（較正の素タスクと完全一致するものは
収集していないため）。**per-frame の厳密な対応は要らない** — 突き合わせは条件単位で行う。

## 前提

劣化は `agentview_image`（正面）にのみ掛かる。手首カメラは常にクリーン
（`env_wrapper.py:290,308`）。なので正面画像だけを差し替える。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

# motion_blur だけ wand(ImageMagick) を使う。無いと 5 タイプ中 1 つだけ静かに落ちる
os.environ.setdefault("MAGICK_HOME", "/opt/homebrew/opt/imagemagick")
os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1",
                  TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_CACHE="/tmp/mpsw/model_weights/hf_cache",
                  HF_HOME="/tmp/mpsw/model_weights/hf_cache")

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(Path.home() / "dev/LIBERO-plus"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from dpo_data_loader import load_episodes  # noqa: E402

POLICY = "/tmp/mpsw/model_weights/policy"
TYPE = {1: "motion", 11: "gaussian", 21: "zoom", 31: "fog", 41: "glass"}

# 摂動の接尾辞を全部剥がして「素のタスク」に落とす。
# `_view_` だけ剥がす実装にしたら、clean エピソードが `_light_2` などを持つため
# キーが一致せず、素タスク 1 個ぶん（8 条件）を取りこぼした。
# collect_dpo.py の STRIP / VIEW2 と同じ範囲を剥がす。
_STRIP = re.compile(r"_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$|_light_[^.]*$"
                    r"|_table_\d+$|_tb_\d+$|_add_\d+$|_language_\d+.*$"
                    r"|_level\d+_sample\d+$")


def scene_of(task: str) -> str:
    """摂動接尾辞を剥がして素のタスク名にする。繰り返し適用して重ね掛けにも対応する。"""
    prev = None
    while prev != task:
        prev = task
        task = _STRIP.sub("", task)
    return task


def degraders():
    """`env_wrapper.py` の実装をそのまま使う（写経すると値がずれる）。"""
    from libero.libero.envs.env_wrapper import (fog, gaussian_blur, glass_blur,
                                                motion_blur, zoom_blur)
    return {"motion": motion_blur, "gaussian": gaussian_blur, "zoom": zoom_blur,
            "fog": fog, "glass": glass_blur}


def load_policy(dev: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    pol = PI05Policy.from_pretrained(POLICY).to(dev)
    pre, _ = make_pre_post_processors(
        pol.config, POLICY,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})
    pol.eval()
    return pol, pre


def make_batch(pre, dev, front, wrist, state, task: str):
    """推論と同じ前処理（180 度回転 → CHW → [0,1]）。揃えないと測る対象が変わる。"""
    b = {"observation.images.image":
         torch.as_tensor(np.transpose(front[::-1, ::-1], (2, 0, 1))[None]
                         .astype(np.float32) / 255.0),
         "observation.images.image2":
         torch.as_tensor(np.transpose(wrist[::-1, ::-1], (2, 0, 1))[None]
                         .astype(np.float32) / 255.0),
         "observation.state":
         torch.as_tensor(np.concatenate([state[:3], state[3:6], state[7:9]])[None]
                         .astype(np.float32)),
         "task": [task]}
    b = pre(b)
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def probe(pol, batch, seed: int = 0):
    """行動チャンクと、視覚特徴（パッチ列 / プール後）を 1 回の forward で取る。

    **seed を固定する。**flow matching は推論ごとに乱数を引くので、
    固定しないと「劣化の影響」と「乱数の違い」が混ざる。
    """
    torch.manual_seed(seed)
    if batch["observation.state"].device.type == "mps":
        torch.mps.manual_seed(seed)
    with torch.no_grad():
        images, _ = pol._preprocess_images(batch)          # noqa: SLF001
        pg = pol.model.paligemma_with_expert.paligemma.model
        feat = pg.get_image_features(images[0].to(torch.float32))
        patch = (feat.last_hidden_state if hasattr(feat, "last_hidden_state")
                 else feat[0] if isinstance(feat, tuple) else feat)
        pool = getattr(feat, "pooler_output", None)
        if pool is None:
            pool = patch.mean(dim=1)
        act = pol.predict_action_chunk(batch)
    return (act[0].float().cpu().numpy(),
            patch.float().flatten().cpu(),
            pool.float().flatten().cpu())


def cos(a, b) -> float:
    return float(torch.nn.functional.cosine_similarity(a[None], b[None])[0])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--calib", action="store_true", help="較正用の指標を書き出す")
    p.add_argument("--frames", type=int, default=8, help="1 条件あたりのフレーム数")
    p.add_argument("--out", default=str(R / "calib_metrics.json"))
    a = p.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    degs = degraders()

    # 較正の条件（素タスク × 劣化タイプ × severity）をタスクリストから読む。
    # **拡張セット（calib_tasks_all.txt）があればそちらを優先する。**
    # 旧セットだけを読んでいて、中間帯タスクを測らないまま
    # 「相関が出ない」と判定しかけた（旧セットは 1/3 の条件が低下 0 の定数だった）。
    tf = R / "calib_tasks_all.txt"
    if not tf.exists():
        tf = R / "calib_tasks.txt"
    print(f"タスクリスト: {tf.name}")
    conds = []
    for line in tf.read_text().splitlines():
        t = line.strip()
        m = re.search(r"_noise_(\d+)$", t)
        if not m:
            continue
        n = int(m.group(1))
        conds.append({"base": re.sub(r"_noise_\d+$", "", t),
                      "type": TYPE.get(((n - 1) // 10) * 10 + 1), "sev": (n - 1) % 10 + 1})

    # 各素タスクに対応する clean フレーム（同一シーンの成功エピソード）
    eps = [e for e in load_episodes(R / "dpo_data")
           if e.success and "_noise_" not in e.task]
    by_scene: dict[str, list] = collections.defaultdict(list)
    for e in eps:
        by_scene[scene_of(e.task)].append(e)
    rng = np.random.default_rng(20260811)

    usable = []
    for c in conds:
        if by_scene.get(scene_of(c["base"])):
            usable.append(c)
    skipped = {c["base"] for c in conds} - {c["base"] for c in usable}
    print(f"較正条件 {len(conds)} → clean フレームがある {len(usable)} 条件")
    for s in sorted(skipped):
        print(f"  ※ 除外（clean が無い）: {s[:60]}")
    if not usable:
        raise SystemExit("★ 突き合わせできる条件が無い")

    print(f"方策を読み込み中（7.5GB、約 2 分）/ device={dev}…")
    pol, pre = load_policy(dev)

    out = []
    for i, c in enumerate(usable, 1):
        pool_eps = by_scene[scene_of(c["base"])]
        gaps, ps, os_ = [], [], []
        for _ in range(a.frames):
            e = pool_eps[int(rng.integers(len(pool_eps)))]
            d = e.load_step(int(rng.integers(0, max(1, e.steps))))
            b0 = make_batch(pre, dev, d["front"], d["wrist"], d["state"], e.instruction)
            a0, p0, o0 = probe(pol, b0)
            np.random.seed(0)          # glass/motion は np.random を使う
            fd = np.asarray(degs[c["type"]](Image.fromarray(d["front"]),
                                            severity=c["sev"]), dtype=np.uint8)
            b1 = make_batch(pre, dev, fd, d["wrist"], d["state"], e.instruction)
            a1, p1, o1 = probe(pol, b1)
            gaps.append(float(np.abs(a0[:, :3] - a1[:, :3]).mean()))
            ps.append(cos(p0, p1)); os_.append(cos(o0, o1))
        c |= {"action_gap": float(np.median(gaps)),
              "patch_sim": float(np.median(ps)),
              "pool_sim": float(np.median(os_)), "n_frames": a.frames}
        out.append(c)
        print(f"[{i}/{len(usable)}] {c['type']:9s} sev{c['sev']:<2d} "
              f"行動差 {c['action_gap']:.4f} / patch {c['patch_sim']:.4f} / "
              f"pool {c['pool_sim']:.4f}", flush=True)
        Path(a.out).write_text(json.dumps({"conditions": out}, ensure_ascii=False))

    print(f"\n保存: {a.out}")
    print("次: venv/bin/python work/analyze_calib.py  → 成功率との相関で指標を選別する")
    return 0


if __name__ == "__main__":
    sys.exit(main())
