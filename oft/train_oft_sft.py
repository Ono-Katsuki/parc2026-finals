#!/usr/bin/env python3
"""OpenVLA-OFT+ を π₀.₅ の成功軌跡で追加学習する（LoRA / L1 回帰）。

## 何を教えるのか — 実測した差分だけを埋める

★ 双方向注意（fork）を入れた後の実測。**共通28タスク・同一seed** で:

```
                        OFT      π₀.₅+AUTOFIX
  Robot Initial States   20%       57%    ← 差の全てがここ
  Camera Viewpoints      68%       75%
  Background Textures    68%       65%    互角
  libero_10（suite）     67%       37%    ← OFT の方が強い
  合計                   52%       62%
```

差 12 エピソードに対し、**Robot だけで 15 エピソード分の負け**。
つまり **Robot Initial States を π₀.₅ 並みにできれば逆転する。**

したがって一律の模倣はしない。`convert_data.select_episodes` で
**libero_10 を除外**（強みを潰さない）し、**Robot を厚くする**。

教師は π₀.₅ の成功ロールアウト（1,139 本 / 125 タスク / 約 15.3 万フレーム、
中央値 123 步・全て 300 步以内、評価セットとの重複 0）。
Robot Initial States は 174 本 / 20 タスクあり、狙う対象のデータは足りている。

**★ 過去の「狙い撃ちは失敗する」教訓との違い:**
π₀.₅ でのオーグメント SFT は「Sensor Noise が弱い**はず**」という推測で重み付けした。
今回は**同一タスク・同一 seed で測った差分**に基づいており、狙う対象が実測で特定できている。

## 学習の構成（原典 vla-scripts/finetune.py から写した。推測はしていない）

```
NUM_PATCHES = get_num_patches() × 画像2枚 + 1（proprio 分）
input_ids   = プロンプト（末尾 29871）+ プレースホルダ 1×56 + STOP(2)
labels      = IGNORE… + (ACTION_TOKEN_BEGIN_IDX+1)×56 + STOP
hidden      = output.hidden_states[-1][:, NUM_PATCHES:-1] をマスクで抽出
loss        = L1Loss(教師, action_head.predict_action(hidden))
```

★ 行動トークナイザは要らない。マスクは「行動トークンか否か」しか見ず、
  ラベルの値は推論時も `ACTION_TOKEN_BEGIN_IDX+1` のダミーが使われている。

## 過去の失敗から入れた歯止め

- **peft のまま保存しない。** マージして保存し、**ベースとの重み差が 0 でないこと**を確認する
  （`PI05Policy` が読めない state_dict を握りつぶして未初期化のまま動く事故を踏んだ）
- **学習率は低めから。** π₀.₅ では重み移動 0.09% で −8.9pt の単調悪化だった
- **途中保存を必ず残す。** 最後だけ保存すると「どこで壊れたか」が分からない
- **前処理は推論と同一。** 180度回転 → JPEG往復 → 224 → center_crop 0.9
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
IMG = 224


# ---- 画像前処理（oft_server.py の _prepare と同一でなければ分布がずれる）----
def _jpeg_roundtrip(a):
    buf = io.BytesIO()
    Image.fromarray(a).convert("RGB").save(buf, format="JPEG", quality=95, subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _center_crop(a, crop_scale=0.9):
    h, w = a.shape[:2]
    f = math.sqrt(crop_scale)
    lo = (1.0 - f) / 2.0
    hi = lo + f
    ys = lo * (h - 1) + np.arange(IMG) * (hi - lo) * (h - 1) / (IMG - 1)
    xs = lo * (w - 1) + np.arange(IMG) * (hi - lo) * (w - 1) / (IMG - 1)
    y0 = np.floor(ys).astype(np.int32); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.floor(xs).astype(np.int32); x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (ys - y0)[:, None, None]; wx = (xs - x0)[None, :, None]
    p = a.astype(np.float32)
    top = p[y0][:, x0] * (1 - wx) + p[y0][:, x1] * wx
    bot = p[y1][:, x0] * (1 - wx) + p[y1][:, x1] * wx
    return np.clip(np.round(top * (1 - wy) + bot * wy), 0, 255).astype(np.uint8)


def prepare(jpg: bytes) -> Image.Image:
    a = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)[::-1, ::-1]
    if a.shape[:2] != (IMG, IMG):
        a = _jpeg_roundtrip(a)
        a = np.asarray(Image.fromarray(a).convert("RGB").resize((IMG, IMG), Image.LANCZOS),
                       dtype=np.uint8)
    return Image.fromarray(_center_crop(a)).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "oft_model"))
    ap.add_argument("--vendor", default=str(Path.home() / "oft_vendor"))
    ap.add_argument("--data", default=str(Path.home() / "w/work/dpo_data"))
    ap.add_argument("--loader", default=str(Path.home() / "w/work"))
    ap.add_argument("--out", default=str(Path.home() / "oft_sft"))
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="原典は 5e-4（15万step前提）。既に56%のモデルへの\n                          小規模追加学習なので控えめから入る")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1,
                    help="勾配累積。all-linear は 40GB に batch 1 でしか乗らないので、\n                          実効バッチをここで稼ぐ（原典は 8GPU×8=64）")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=0, help="0 より大きければ --steps を無視し、学習サンプル数×epochs÷batch を step 数にする(データ量で決める)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-eps", type=int, default=None)
    ap.add_argument("--meta", default=str(Path.home() / "task_meta.json"),
                    help="task_id → {suite, category}。配合に使う")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="★ 過学習テスト用。N サンプルに絞る。学習ループが正しければ\n                          loss がほぼ 0 に落ちる（丸暗記できるはず）")
    ap.add_argument("--dagger-only-failed", action="store_true",
                    help="OFT が失敗したエピソードの状態だけを使う")
    ap.add_argument("--bench", type=int, default=0, help="N ステップだけ回して所要を測る")
    ap.add_argument("--self-data", default="",
                    help="自己蒸留に使う OFT 自身のロールアウト（npz ディレクトリ）")
    ap.add_argument("--self-frac", type=float, default=0.0,
                    help="混合比。0.1 なら学習サンプルの 1 割を自己蒸留にする")
    ap.add_argument("--self-stride", type=int, default=8,
                    help="自己ロールアウトのチャンク長。OFT は 8（本体の π₀.₅ は 10）")
    ap.add_argument("--seed", type=int, default=0,
                    help="サンプル抽出のシード。既定 0 は過去の学習と同一の抽出列。\n"
                         "設計を変えずに別の重みを得たいときはここだけ変える")
    ap.add_argument("--curate-frac", type=float, default=None,
                    help="★ 教師軌跡を採点式の 4 指標（步数/|SPARC|/jerk/経路長）で選抜する。\n"
                         "0.5 なら (category, suite) の層ごとに上位半分だけ残す。\n"
                         "既定 None は選抜なし＝v4/v5/v6 と同じ一様抽出")
    ap.add_argument("--resume", default="",
                    help="★09/30 続きから: このディレクトリ(save_adapter の出力 + optimizer.pt + trainer_state.json)の LoRA・頭部・AdamW と"
                         "抽出の乱数を戻し、その step の次から回す。学習率は一定・抽出は seed 固定なので、切らずに回したのと同じ学習になる。"
                         "配合(n_main)・batch・accum・seed・lr が違えば止める(別物を黙って学習しない)")
    ap.add_argument("--resume-check", action="store_true",
                    help="★09/30 --resume の読み込み(LoRA・頭部・AdamW)だけ確かめて終わる(データは読まない。box の試験用)")
    ap.add_argument("--save-opt", action="store_true",
                    help="★09/30 最終 ckpt に AdamW と抽出の乱数(trainer_state.json)も保存する(--resume の元)")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="★10/02 物の位置の補助課題の重み(0=無効、ユーザーの指示)。"
                         "注釈(objpos)つきのフレームで、行動と同じ内部表現から 指示の物・行き先・避ける物(近い順 K 個)の手先からの位置を当てさせる。本番の行動の出し方は変えない")
    ap.add_argument("--aux-query-frac", type=float, default=0.3,
                    help="注釈つきフレームのうち「〇〇はどこ？」の質問サンプルに替える割合(行動の損失は掛けない)")
    ap.add_argument("--aux-k", type=int, default=3, help="避ける物(指示の物と行き先以外)の近い順の個数")
    ap.add_argument("--aux-contact", type=float, default=0.0,
                    help="★10/02 ②「このまま進むと当たる」の重み(0=無効): --aux-horizon step 以内に何かに当たるか(BCE)と当たる物の位置。"
                         "PARC_AUX_FAIL=1 で接触の失敗フレームを補助課題だけのサンプルとして足す(行動の損失なし)")
    ap.add_argument("--aux-horizon", type=int, default=16)
    ap.add_argument("--aux-pos-weight", type=float, default=8.0, help="接触の予測の BCE の正例の重み(正例は少ない)")
    # ★ 10/04 DPO(ユーザーの指示): R1 自身の「当たらず達成」と「当たって失格」の対(work/dpo_contact_pairs.py)。
    #   同じ状態 s_l で a_w(近い状態の当たらなかった本の行動)≻ a_l(当たった本の行動)。OFT は L1 回帰なのでラプラス分布の対数尤度として
    #   logit = β·[(d_ref(a_w) − d(a_w)) − (d_ref(a_l) − d(a_l))]、d = 8 步×7 の平均 |a − â|。参照は出発点(LoRA を外した本体 + 最初の頭部)
    ap.add_argument("--dpo-pairs", default="", help="対の JSON(work/dpo_pairs/contact_pairs.json)")
    ap.add_argument("--dpo-root", default="", help="対のファイルのあるプールの親(box は $R2_DATA、Mac は work)")
    ap.add_argument("--dpo-weight", type=float, default=0.0, help="DPO の損失の重み(0 = 使わない)")
    ap.add_argument("--dpo-beta", type=float, default=20.0)
    ap.add_argument("--dpo-batch", type=int, default=2, help="1 step あたりの対の数")
    ap.add_argument("--dpo-every", type=int, default=1, help="何 step ごとに DPO の損失を足すか")
    ap.add_argument("--dpo-max", type=int, default=0, help="使う対の上限(0 = 全部、seed で並べ替えてから切る)")
    # ★ 10/05 Codex のセカンドオピニオン: 記録の負け側は 581/667 がチャンクの途中から始まり、「その観測から R1 が出す 8 step」ではない。
    #   ref = 参照(出発点の R1)がその観測で出す 8 step を負け側にする(記録の行動は使わない)。data = 従来どおり記録の行動。
    ap.add_argument("--dpo-loser", default="data", choices=["data", "ref"], help="負け側の行動: data = 対の記録 / ref = 参照の出力")
    ap.add_argument("--dpo-holdout", type=float, default=0.0,
                    help="元エピソード(プール・ファイル・ep)単位でこの割合の対を学習から外し、保存ごとに選好の伸びを測る")
    a = ap.parse_args()
    # ★ 09/30 途中の再開点: PARC_RESUME_DIR に PARC_RESUME_EVERY step ごと(勾配累積の切れ目)に上書き保存する(枠切れ・中断から続ける用)
    resume_dir = Path(os.environ["PARC_RESUME_DIR"]) if os.environ.get("PARC_RESUME_DIR") else None
    resume_every = int(os.environ.get("PARC_RESUME_EVERY", "0") or 0)
    if resume_every and resume_every % a.accum:
        resume_every = (resume_every // a.accum + 1) * a.accum   # 勾配累積の途中で保存すると溜めた勾配が失われる

    sys.path.insert(0, a.vendor)
    sys.path.insert(0, a.loader)
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from peft import LoraConfig, get_peft_model
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.vla.constants import (ACTION_DIM, ACTION_TOKEN_BEGIN_IDX,
                                         IGNORE_INDEX, NUM_ACTIONS_CHUNK, STOP_INDEX)
    from convert_data import iter_samples

    # ★ MPS 対応（F4）。CUDA > MPS > CPU の順で選ぶ。
    dev = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={dev}", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True).to(dev)
    vla.vision_backbone.num_images_in_input = 2
    llm_dim = getattr(vla, "llm_dim", None) or vla.config.text_config.hidden_size
    NUM_PATCHES = vla.vision_backbone.get_num_patches() * 2 + 1  # +1 は proprio
    print(f"NUM_PATCHES={NUM_PATCHES}", flush=True)

    def _strip(sd):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

    ah = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
    ah.load_state_dict(_strip(torch.load(f"{a.model}/action_head--150000_checkpoint.pt",
                                         map_location="cpu", weights_only=False)))
    ah = ah.to(torch.float32).to(dev)   # ★ fp32 master（下の注記参照）
    pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
    pp.load_state_dict(_strip(torch.load(f"{a.model}/proprio_projector--150000_checkpoint.pt",
                                         map_location="cpu", weights_only=False)))
    pp = pp.to(torch.float32).to(dev)   # ★ fp32 master
    ah_ref = pp_ref = None
    if a.dpo_weight > 0:
        ah_ref = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
        ah_ref.load_state_dict(_strip(torch.load(f"{a.model}/action_head--150000_checkpoint.pt", map_location="cpu", weights_only=False)))
        pp_ref = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
        pp_ref.load_state_dict(_strip(torch.load(f"{a.model}/proprio_projector--150000_checkpoint.pt", map_location="cpu", weights_only=False)))
        ah_ref = ah_ref.to(torch.float32).to(dev).eval(); pp_ref = pp_ref.to(torch.float32).to(dev).eval()
        for _p in list(ah_ref.parameters()) + list(pp_ref.parameters()):
            _p.requires_grad_(False)

    # ★ target_modules="all-linear" は **視覚バックボーンと projector にも LoRA を掛ける**。
    #   原典 finetune.py:846-853 と同じ設定であり意図的。
    #   （以前ここに「言語側のみ」と書いていたのはコードと矛盾していた）
    # ★ 原典 openvla-oft の LIBERO.md 推奨に合わせる:
    #   r=32 / lora_alpha=min(r,16)=16 / dropout 0 / target_modules="all-linear"
    #   init_lora_weights="gaussian"
    # 我々は当初 alpha=r*2=64（4倍強い）で q_proj/v_proj のみに掛けていた。
    # 公式は全線形層を対象にしている。
    vla = get_peft_model(vla, LoraConfig(
        r=a.lora_r, lora_alpha=min(a.lora_r, 16), lora_dropout=0.0,
        target_modules="all-linear", init_lora_weights="gaussian", bias="none"))
    vla.print_trainable_parameters()
    if dev == "mps":
        # ★ 読み込み・LoRA 付与の過程で溜まったキャッシュブロックを返す。
        #   MPS の allocator は解放済みでも保持し続け、断片化で 50MB の確保に失敗する
        import gc; gc.collect(); torch.mps.empty_cache()
        print(f"★ MPS 使用量(LoRA後) {torch.mps.current_allocated_memory()/2**30:.1f} GiB", flush=True)

    # ★★ 学習可能パラメータを fp32 に上げる（fp32 master copy）。
    #
    # ベースは bf16 で読んでいるので、peft が作る LoRA も既定で bf16 になる。
    # bf16 は仮数 8bit しかなく、**1 ULP 未満の更新が丸め捨てられる**。
    # π₀.₅ 側の実測: 2000 step 回した後も gemma_expert の
    #   **93% の要素が base とビット単位で完全同一**（＝一度も動いていない）
    #   相対移動量 0.165〜0.518% で、スコア差はそれに比例（−0.4 〜 −3.9pt）
    # つまり「学習して悪くなった」のではなく
    # 「学習できないまま、動いた分だけ事前学習の性能を失っていた」。
    #
    # 20 サンプルの過学習テスト（loss 0.065→0.010）が通ったのは勾配が大きく
    # ULP を越えたためで、実データの微小勾配では通らない。
    # **この検証はループの健全性しか示さず、dtype の問題を検出できない。**
    n_up = 0
    for prm in vla.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
            n_up += prm.numel()
    print(f"★ fp32 に上げた学習可能パラメータ {n_up:,}", flush=True)

    params = [p for p in vla.parameters() if p.requires_grad] + \
             list(ah.parameters()) + list(pp.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)   # ★ wd は既定 0.01（原典 finetune.py:935 も未指定）
    resume_state = load_resume(Path(a.resume), vla, ah, pp, opt, dev) if a.resume else None
    if a.resume_check:
        n_st = sum(len(v) for v in opt.state_dict()["state"].values())
        print(f"★ --resume-check OK: step {resume_state['step'] if resume_state else '-'}、AdamW の状態 {n_st} 個、n_main {resume_state and resume_state.get('n_main')}", flush=True)
        return 0

    vla.train()   # ★ from_pretrained 後は eval のまま。原典 finetune.py:1033 も呼ぶ
    # ★ MPS 24GB 対策（F4）: 活性を保存せず再計算する。7B の forward 活性 ~12GB が数百MBに。
    #   計算は +30〜40% 遅くなるが、乗らなければ 0 なので比較の余地なし。CUDA では既定 off。
    if dev == "mps":
        # ★ PEFT 包装越しの enable は prismatic の言語塔まで届いていなかった
        #   （step1 の forward だけで +12GB ＝ 活性が保存されたまま）。
        #   実体の LLaMA と vision tower に直接掛ける。
        base = vla.get_base_model() if hasattr(vla, "get_base_model") else vla
        lm = base.language_model
        lm.gradient_checkpointing_enable()
        lm.enable_input_require_grads()
        n_ck = sum(getattr(m, "gradient_checkpointing", False)
                   for m in lm.modules())
        print(f"★ LLM checkpointing 有効（適用層 {n_ck}）", flush=True)
        # ★ 犯人は vision tower（単独で +10.6GB。LLM は checkpointing が効いて +0.6GB）。
        #   timm の set_grad_checkpointing は prismatic が forward を
        #   get_intermediate_layers に差し替えているため素通りする。
        #   ブロック単位で直接 checkpoint に包む。
        from torch.utils.checkpoint import checkpoint as _ckpt
        n_blk = 0
        for fe in (base.vision_backbone.featurizer,
                   getattr(base.vision_backbone, "fused_featurizer", None)):
            if fe is None or not hasattr(fe, "blocks"):
                continue
            for blk in fe.blocks:
                orig = blk.forward
                blk.forward = (lambda o: lambda x: _ckpt(o, x, use_reentrant=False))(orig)
                n_blk += 1
        print(f"★ vision checkpointing をブロック直包みで有効（{n_blk} ブロック）", flush=True)
        # ★ どの段が食っているかを 1 step 目だけ実測する
        def _probe(name):
            def hook(*_):
                print(f"★ [{name}] 後 {torch.mps.current_allocated_memory()/2**30:.1f} GiB", flush=True)
            return hook
        base.vision_backbone.register_forward_hook(_probe("vision"))
        base.projector.register_forward_hook(_probe("projector"))
        for i, blk in enumerate(lm.model.layers):
            if i % 8 == 0 or i == len(lm.model.layers) - 1:
                blk.register_forward_hook(_probe(f"llm層{i}"))

    print("データを読み込み中…", flush=True)
    # task_id → {suite, category}。配合（Robot を厚く / libero_10 を除外）に使う。
    meta = {}
    if a.meta and Path(a.meta).is_file():
        try:
            meta = json.load(open(a.meta))
        except (json.JSONDecodeError, OSError) as e:
            print(f"配合メタを読めないので無指定で続行: {e}", flush=True)
        print(f"配合メタ {len(meta)} タスク", flush=True)
    import convert_data as _cd
    # ★ DAgger 貼り替えプールは **別スキーマ**（tstate/taction/tidx）。
    #   境界抽出とチャンク化が収集時に済んでいるので専用の読み出しを使う。
    if _cd.is_dagger_dir(Path(a.data)):
        print("★ DAgger 形式のデータを検出 → iter_dagger を使う", flush=True)
        samples = list(_cd.iter_dagger(Path(a.data), a.max_eps,
                                       only_failed=a.dagger_only_failed))
    elif (Path(a.data) / "GROUPS.json").is_file():
        # ★ bal レグ（oft_gpu/make_mix.py --leg bal）。データがソース別のサブディレクトリ
        #   {group: stride} に分かれている（π₀.₅産=10 / OFT産=8 / 人手=10）。
        #   グループごとに CHUNK_STRIDE を切り替えて iter_samples を回し、結合する。
        #   環境変数 PARC_CHUNK_STRIDE はここでは使わない（--self-data と同じ切替方式）。
        groups = json.load(open(Path(a.data) / "GROUPS.json"))
        samples = []
        for sub, stride in groups.items():
            d = Path(a.data) / sub
            if not d.is_dir():
                print(f"  (グループ {sub} 無し → 飛ばす)", flush=True)
                continue
            keep = _cd.CHUNK_STRIDE
            _cd.CHUNK_STRIDE = int(stride)
            iter_samples._stride_told = False
            try:
                s_ = list(iter_samples(d, a.max_eps, meta=meta or None,
                                       curate_frac=a.curate_frac))
            finally:
                _cd.CHUNK_STRIDE = keep
            print(f"★ グループ {sub}: stride={stride} → {len(s_):,} フレーム", flush=True)
            samples += s_
        print(f"★ GROUPS.json {list(groups)} を結合: {len(samples):,} フレーム"
              f"（PARC_CHUNK_STRIDE は無視）", flush=True)
    else:
        samples = list(iter_samples(Path(a.data), a.max_eps, meta=meta or None,
                                    curate_frac=a.curate_frac))
    n_main = len(samples)
    a.data_sig = _data_sig(Path(a.data))

    # ★ 自己蒸留の錨。OFT 自身の成功軌跡を割合 --self-frac だけ混ぜる。
    #
    #   本体の教師は π₀.₅ の軌跡なので、一律に模倣させると
    #   **OFT が既に勝っている領域まで π₀.₅ の水準に引き下げる**（上限が π₀.₅ になる）。
    #   配合で libero_10 を間引くのはその部分的な対処だが、
    #   苦手カテゴリの中にも OFT が勝っている個別タスクは残る。
    #   自分の成功軌跡を錨にすると、その部分が保たれる。
    #
    #   ★★ チャンク長が違う点に注意。
    #     π₀.₅ の収集は CHUNK 10、OFT の自己ロールアウトは CHUNK 8。
    #     iter_samples はチャンク境界のフレームだけを採るので、
    #     **ソースごとに STRIDE を切り替えないと片方が壊れた教師になる**
    #     （「新しい観測を見て古い行動を答えろ」を教えることになる）。
    if a.self_data and a.self_frac > 0:
        want = int(n_main * a.self_frac / max(1e-9, 1.0 - a.self_frac))
        keep = _cd.CHUNK_STRIDE
        _cd.CHUNK_STRIDE = a.self_stride
        try:
            self_s = list(iter_samples(Path(a.self_data), None, meta=None))
        finally:
            _cd.CHUNK_STRIDE = keep
        random.Random(20260813).shuffle(self_s)
        if want and len(self_s) > want:
            self_s = self_s[:want]
        samples = samples + self_s
        print(f"★ 自己蒸留を混合: 本体 {n_main:,}（STRIDE {keep}） + "
              f"自己 {len(self_s):,}（STRIDE {a.self_stride}） = "
              f"{len(self_s)/max(len(samples),1)*100:.1f}%", flush=True)

    if a.max_samples:
        samples = samples[:a.max_samples]
        print(f"★ 過学習テスト: {len(samples)} サンプルに限定", flush=True)
    print(f"学習サンプル {len(samples)}", flush=True)

    tok = proc.tokenizer
    N_ACT = ACTION_DIM * NUM_ACTIONS_CHUNK
    OFF_C = 6 + 3 * a.aux_k            # 接触の予測(ロジット 1)と当たる物の位置(3)
    AUXD = OFF_C + 4
    qrng = np.random.default_rng(a.seed + 7)
    import re as _re

    def _pretty(n: str) -> str:   # akita_black_bowl_1 → black bowl、box_of_vegetable_juice__1_1 → box of vegetable juice、wooden_cabinet_1 → cabinet
        n = _re.sub(r"_+\d+(?=_|$)", "", n)
        for pre in ("akita_", "flat_", "wooden_"):
            n = n.replace(pre, "")
        return _re.sub(r"_+", " ", n).strip()
    if a.aux_weight > 0 or a.aux_contact > 0:
        n_aux = sum(1 for s_ in samples if len(s_) > 6)
        n_only = sum(1 for s_ in samples if len(s_) > 6 and len(s_[6]) > 4 and s_[6][4][0])
        n_hit = sum(1 for s_ in samples if len(s_) > 6 and len(s_[6]) > 4 and 0 <= s_[6][4][1] < a.aux_horizon)
        print(f"★ ② 接触の予測: 重み {a.aux_contact} / 補助課題だけの失敗フレーム {n_only:,} / {a.aux_horizon} step 以内に当たる {n_hit:,}", flush=True)
        print(f"★ 補助課題(物の位置): 重み {a.aux_weight} / 注釈つきフレーム {n_aux:,} / {len(samples):,}(質問の割合 {a.aux_query_frac}、避ける物 {a.aux_k} 個)", flush=True)
        if n_aux == 0:
            raise SystemExit("★ --aux-weight > 0 なのに注釈(objpos)つきのフレームが 0。データを確認すること")

    def build_batch(idx):
        """原典 predict_action と同じ入力構成を作る。"""
        ims_f = [prepare(samples[i][0]) for i in idx]
        ims_w = [prepare(samples[i][1]) for i in idx]
        prompts = [f"In: What action should the robot take to {samples[i][4].lower()}?\nOut:"
                   for i in idx]
        # ★ 10/02 補助課題: 注釈つきフレームは 指示の物(0:3)・行き先(3:6)・避ける物 K 個(6:) の手先からの位置(m)を目標にする。
        #   割合 --aux-query-frac で「〇〇はどこ？」の質問に替える(0:3 だけ・行動の損失なし)。乱数は抽出列と別系統(qrng)
        aux_t = torch.zeros(len(idx), AUXD); aux_m = torch.zeros(len(idx), AUXD); qmask = [False] * len(idx)
        if a.aux_weight > 0 or a.aux_contact > 0:
            for b, i in enumerate(idx):
                if len(samples[i]) <= 6:
                    continue
                rel, names, ti, di = samples[i][6][:4]
                cinfo = samples[i][6][4] if len(samples[i][6]) > 4 else (False, -1, -1)
                kinds = samples[i][6][5] if len(samples[i][6]) > 5 else ("o",) * len(names)   # o 動かせる物 / f 固定物 / r 行き先の領域
                rel = np.asarray(rel, np.float32)
                if cinfo[0]:
                    qmask[b] = True   # 失敗フレーム = 補助課題だけ(行動の損失なし)
                if a.aux_contact > 0:   # ② H step 以内に当たるか、当たるならその物の位置
                    hit = 0 <= cinfo[1] < a.aux_horizon
                    aux_t[b, OFF_C] = 1.0 if hit else 0.0; aux_m[b, OFF_C] = 1.0
                    if hit and cinfo[2] >= 0:
                        aux_t[b, OFF_C + 1:OFF_C + 4] = torch.from_numpy(rel[cinfo[2]]); aux_m[b, OFF_C + 1:OFF_C + 4] = 1.0
                if a.aux_weight <= 0:
                    continue
                if not cinfo[0] and qrng.random() < a.aux_query_frac:
                    cand = [j for j in range(len(names)) if kinds[j] in ("o", "f")] or list(range(len(names)))
                    k = cand[int(qrng.integers(0, len(cand)))]
                    prompts[b] = f"In: Where is the {_pretty(names[k])}?\nOut:"
                    aux_t[b, 0:3] = torch.from_numpy(rel[k]); aux_m[b, 0:3] = 1.0; qmask[b] = True
                    continue
                if ti >= 0:
                    aux_t[b, 0:3] = torch.from_numpy(rel[ti]); aux_m[b, 0:3] = 1.0
                if di >= 0:
                    aux_t[b, 3:6] = torch.from_numpy(rel[di]); aux_m[b, 3:6] = 1.0
                others = sorted((j for j in range(len(names)) if j not in (ti, di) and kinds[j] == "o"), key=lambda j: float(np.linalg.norm(rel[j])))
                for kk, j in enumerate(others[:a.aux_k]):
                    aux_t[b, 6 + 3 * kk:9 + 3 * kk] = torch.from_numpy(rel[j]); aux_m[b, 6 + 3 * kk:9 + 3 * kk] = 1.0
        # 画像は 1 枚ずつ processor に通し、pixel_values を dim=1 で連結（推論と同じ）
        pv = []
        ids_list = []
        for p_, f_, w_ in zip(prompts, ims_f, ims_w):
            e1 = proc(p_, f_)
            e2 = proc(p_, w_)
            pv.append(torch.cat([e1["pixel_values"], e2["pixel_values"]], dim=1))
            ids_list.append(e1["input_ids"][0])
        # 末尾の空トークン 29871 を推論と同様に補う
        ids_list = [t if t[-1].item() == 29871
                    else torch.cat([t, torch.tensor([29871], dtype=t.dtype)]) for t in ids_list]
        L = max(len(t) for t in ids_list)
        B = len(idx)
        input_ids = torch.full((B, L + N_ACT + 1), tok.pad_token_id or 0, dtype=torch.long)
        attn = torch.zeros((B, L + N_ACT + 1), dtype=torch.long)
        labels = torch.full((B, L + N_ACT + 1), IGNORE_INDEX, dtype=torch.long)
        # ★ 原典は **右詰め**（prismatic/util/data_utils.py の
        #   PaddedCollatorForActionPrediction が padding_side="right" を assert している）。
        #   当初は左詰めにしていた。fork の注意マスクは最終行を複製する実装で、
        #   パッド位置の想定が変わると挙動が読めない。原典に合わせる。
        for b, t in enumerate(ids_list):
            n = len(t)
            input_ids[b, :n] = t
            input_ids[b, n:n + N_ACT] = 1      # プレースホルダ（原典と同じ値 1）
            input_ids[b, n + N_ACT] = STOP_INDEX
            attn[b, :n + N_ACT + 1] = 1        # 残り（右側）がパディング
            labels[b, n:n + N_ACT] = ACTION_TOKEN_BEGIN_IDX + 1
            labels[b, n + N_ACT] = STOP_INDEX
        prop = torch.tensor(np.stack([samples[i][2] for i in idx]), dtype=torch.bfloat16)
        tgt = torch.tensor(np.stack([samples[i][3] for i in idx]), dtype=torch.bfloat16)
        # ★ 末尾パディング（最後の行動の繰り返し）を損失から外すためのマスク。
        #   旧形式のサンプル（5要素）には n_real が無いので全数有効として扱う
        # ★ マスクの単位はチャンクの步数(8)であって行動トークン数(N_ACT=56)ではない。
        #   tgt/pred は (B, 8, 7) で来る（最初 N_ACT で作ってしまい形状不一致で落ちた）
        nr = [samples[i][5] if len(samples[i]) > 5 else NUM_ACTIONS_CHUNK for i in idx]
        vm = torch.zeros(len(idx), NUM_ACTIONS_CHUNK)
        for b, k in enumerate(nr):
            vm[b, :k] = 0.0 if qmask[b] else 1.0
        return (input_ids.to(dev), attn.to(dev), torch.cat(pv, 0).to(dev, torch.bfloat16),
                labels.to(dev), prop.to(dev), tgt.to(dev), vm.to(dev), aux_t.to(dev), aux_m.to(dev))

    # ★ サンプル抽出のシード。既定 0 は過去の学習（v4）と同一で、抽出列がビット単位で再現される。
    #   **設計を一切変えずに別の重みを得たいときは、ここだけ変える。**
    #   同じプールから別の 2,000 本を引くだけなので期待品質は同分布のまま、
    #   出来上がる重みは確実に別物になる。錨のような設計変更と違い、品質を動かすリスクが無い。
    rng = np.random.default_rng(a.seed)
    # ★ 錨の差し込みは **別の乱数系列**で決める。
    #   同じ rng を使うと乱数を消費して本体の抽出列がずれ、
    #   「錨を足した」だけのつもりが「別のデータで学習した」になってしまう。
    arng = np.random.default_rng(20260813)
    n_anchor = len(samples) - n_main
    dpo_start = len(samples); dpo_aw = None; dpo_hw = None; hold_start = None
    if a.dpo_weight > 0 and a.dpo_pairs:
        import collections as _co
        _alo, _ahi, _plo, _phi = _cd.load_norm()
        _pairs = json.loads(Path(a.dpo_pairs).read_text())
        _pairs = [_pairs[k] for k in np.random.default_rng(a.seed + 11).permutation(len(_pairs))]
        if a.dpo_max:
            _pairs = _pairs[:a.dpo_max]
        _hold = []
        if a.dpo_holdout > 0:
            _key = lambda p_: tuple(map(str, p_.get("src", p_["l"][:3])))   # ★ 経路の途中の組は元の R1 の 1 本(src)で束ねる
            _srcs = sorted({_key(p_) for p_ in _pairs})
            _hn = int(round(len(_srcs) * a.dpo_holdout))
            _hs = {_srcs[i] for i in np.random.default_rng(a.seed + 29).permutation(len(_srcs))[:_hn]}
            _hold = [p_ for p_ in _pairs if _key(p_) in _hs]
            _pairs = [p_ for p_ in _pairs if _key(p_) not in _hs]
            print(f"★ DPO 検証用: 元エピソード {_hn}/{len(_srcs)} の対 {len(_hold)} を学習から外す", flush=True)
        _ntr = len(_pairs); _pairs = _pairs + _hold
        _need = _co.defaultdict(list)
        for k, pr_ in enumerate(_pairs):
            _need[(pr_["l"][0], pr_["l"][1])].append(("l", k)); _need[(pr_["w"][0], pr_["w"][1])].append(("w", k))
        _l = [None] * len(_pairs); _w = [None] * len(_pairs)

        def _chunk(ac, t):
            ix = [min(t + j, len(ac) - 1) for j in range(NUM_ACTIONS_CHUNK)]
            return _cd.action_env_to_oft(ac[ix], _alo, _ahi).astype(np.float32)
        for (pool, fname), refs in _need.items():
            d_ = np.load(Path(a.dpo_root) / pool / fname, allow_pickle=True); m_ = json.loads(str(d_["meta"]))
            for side, k in refs:
                ep, t = _pairs[k][side][2], _pairs[k][side][3]
                ac = np.asarray(d_[f"action_{ep}"], np.float32)
                if side == "w":
                    _w[k] = _chunk(ac, t)
                else:
                    st = np.asarray(d_[f"state_{ep}"], np.float32)
                    fr = _cd.jpeg_list(d_[f"front_{ep}"]); wr = _cd.jpeg_list(d_[f"wrist_{ep}"])
                    _l[k] = (fr[t], wr[t], _cd.proprio_env_to_oft(st[t], _plo, _phi), _chunk(ac, t), m_["instruction"], NUM_ACTIONS_CHUNK)
        _ok = [k for k in range(_ntr) if _l[k] is not None and _w[k] is not None]
        _okh = [k for k in range(_ntr, len(_pairs)) if _l[k] is not None and _w[k] is not None]
        samples = samples + [_l[k] for k in _ok]
        dpo_aw = torch.tensor(np.stack([_w[k] for k in _ok]), dtype=torch.float32)
        if _okh:
            hold_start = len(samples)
            samples = samples + [_l[k] for k in _okh]
            dpo_hw = torch.tensor(np.stack([_w[k] for k in _okh]), dtype=torch.float32)
        print(f"★ DPO: 対 {len(_ok):,} / {_ntr:,}(重み {a.dpo_weight}、β {a.dpo_beta}、{a.dpo_batch} 対/step、{a.dpo_every} step ごと、"
              f"負け側 {a.dpo_loser}、検証 {len(_okh)} 対)", flush=True)
    drng = np.random.default_rng(a.seed + 23)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_steps = a.bench or a.steps
    if a.epochs > 0 and not a.bench:   # ★ 1 epoch = 学習サンプル(錨を除く)を batch で割った micro-batch 数。save_every の倍数に切り上げ
        n_steps = int(math.ceil(a.epochs * n_main / a.batch))
        n_steps = int(math.ceil(n_steps / a.save_every) * a.save_every)
        print(f"★ --epochs {a.epochs}: 学習サンプル {n_main:,} / batch {a.batch} → {n_steps:,} step", flush=True)
    (out / "STEPS.txt").write_text(str(n_steps) + "\n")   # chain が最終 ckpt 名を知るため
    start = 0
    n_drawn_anchor = 0
    if resume_state:
        for k, want in (("n_main", n_main), ("batch", a.batch), ("accum", a.accum), ("seed", a.seed), ("lr", a.lr)):
            if resume_state.get(k) != want:
                raise SystemExit(f"★ --resume: {k} が違う(保存時 {resume_state.get(k)} / 今回 {want})。同じ配合・設定の続きでないので止める")
        if resume_state.get("data_sig") and a.data_sig and resume_state["data_sig"] != a.data_sig:
            raise SystemExit(f"★ --resume: 配合の中身が違う(SELECT の sha1 保存時 {resume_state['data_sig']} / 今回 {a.data_sig})。"
                             "本数が同じ別の配合の続きを黙って学習しないよう止める")
        start = int(resume_state["step"])
        if start >= n_steps:
            raise SystemExit(f"★ --resume: 保存 step {start} ≥ 目標 {n_steps}")
        rng.bit_generator.state = resume_state["rng"]
        arng.bit_generator.state = resume_state["arng"]
        n_drawn_anchor = int(resume_state.get("n_drawn_anchor", 0))
        print(f"★ --resume: step {start + 1} から {n_steps} まで(抽出の乱数も step {start} の位置から)", flush=True)
    t0 = time.time()
    def _dpo_holdout_eval(step_):
        """★ 10/05 学習に使わない元エピソードの対で、選好の logit・acc・先生への寄り(1 − d(方策,先生)/d(参照,先生))を測る。"""
        _dl2 = lambda P_, A_: (P_.float() - A_).abs().mean(dim=(1, 2))
        lg_all, fw_all, mv_all = [], [], []
        with torch.no_grad():
            for i0 in range(0, len(dpo_hw), 2):
                jd_ = np.arange(hold_start + i0, hold_start + min(i0 + 2, len(dpo_hw)))
                h_ids, h_attn, h_pv, h_lab, h_prop, h_tgt, _a1, _a2, _a3 = build_batch(jd_)
                with torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
                    o_h = vla(input_ids=h_ids, attention_mask=h_attn, pixel_values=h_pv, labels=h_lab,
                              output_hidden_states=True, proprio=h_prop, proprio_projector=pp)
                m_h = get_current_action_mask(h_lab[:, 1:]) | get_next_actions_mask(h_lab[:, 1:])
                p_h = ah.predict_action(o_h.hidden_states[-1][:, NUM_PATCHES:-1][m_h].reshape(len(jd_), N_ACT, -1).float())
                with vla.disable_adapter(), torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
                    o_hr = vla(input_ids=h_ids, attention_mask=h_attn, pixel_values=h_pv, labels=h_lab,
                               output_hidden_states=True, proprio=h_prop, proprio_projector=pp_ref)
                p_hr = ah_ref.predict_action(o_hr.hidden_states[-1][:, NUM_PATCHES:-1][m_h].reshape(len(jd_), N_ACT, -1).float())
                a_hw = dpo_hw[jd_ - hold_start].to(dev)
                a_hl = h_tgt.float() if a.dpo_loser == "data" else p_hr.float()
                lg = a.dpo_beta * ((_dl2(p_hr, a_hw) - _dl2(p_h, a_hw)) - (_dl2(p_hr, a_hl) - _dl2(p_h, a_hl)))
                lg_all += lg.float().cpu().tolist()
                fw_all += (1.0 - _dl2(p_h, a_hw) / _dl2(p_hr, a_hw).clamp(min=1e-6)).float().cpu().tolist()
                mv_all += _dl2(p_h, p_hr).float().cpu().tolist()
        print(f"★ DPO 検証 step {step_}({len(lg_all)} 対、学習に使わない元エピソード): logit 平均 {np.mean(lg_all):+.3f}  "
              f"acc {np.mean(np.asarray(lg_all) > 0):.2f}  先生への寄り {np.mean(fw_all):+.3f}  参照からの動き {np.mean(mv_all):.4f}", flush=True)

    losses = []
    aux_losses = []
    con_losses = []
    dpo_losses = []; dpo_accs = []; dpo_dist = []
    for step in range(start + 1, n_steps + 1):
        # ★★ 抽出範囲を **本体だけ** に固定する。
        #   `len(samples)` にすると錨を足した分だけ範囲が広がり、
        #   同じ seed でも引かれるインデックスが全部ずれる。
        #   ここを n_main に固定することで、**錨なしの過去の学習と抽出列が完全に一致**し、
        #   差分が錨だけになる（原因の切り分けができる）。
        idx = rng.integers(0, n_main, a.batch)
        if n_anchor:
            # 確率 self_frac で錨に差し替える。本体の列は上で確定済みなので影響しない。
            for _j in range(len(idx)):
                if arng.random() < a.self_frac:
                    idx[_j] = n_main + arng.integers(0, n_anchor)
                    n_drawn_anchor += 1
        input_ids, attn, pv, labels, prop, tgt, vm, aux_t, aux_m = build_batch(idx)
        # ★ 重みは fp32、計算は bf16。原典 finetune.py:327 も autocast を使う。
        if dev == "mps" and step <= 3:
            print(f"★ MPS 使用量(step{step}前) {torch.mps.current_allocated_memory()/2**30:.1f} GiB", flush=True)
        with torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
            out_ = vla(input_ids=input_ids, attention_mask=attn, pixel_values=pv,
                       labels=labels, output_hidden_states=True,
                       proprio=prop, proprio_projector=pp)
        gt_ids = labels[:, 1:]
        m = get_current_action_mask(gt_ids) | get_next_actions_mask(gt_ids)
        h = out_.hidden_states[-1][:, NUM_PATCHES:-1]
        ah_in = h[m].reshape(len(idx), N_ACT, -1).float()   # 頭部は fp32
        pred = ah.predict_action(ah_in)
        # ★ パディング位置を除いた L1。重みの総和で割るので loss の尺度は変わらない
        #   （vm が全 1 なら L1Loss().mean() とビット一致する形）
        w = vm[:, :, None]
        loss = ((tgt.float() - pred.float()).abs() * w).sum() / (w.sum() * pred.shape[-1]).clamp(min=1.0)
        total = loss
        if a.aux_weight > 0 or a.aux_contact > 0:
            pooled = ah_in.mean(dim=1)
            if _AUX["net"] is None:
                _aux_init(pooled.shape[-1], AUXD, dev, a.lr)
            pa = _AUX["net"](pooled)
            l1m = aux_m.clone(); l1m[:, OFF_C] = 0.0   # 接触のロジットは L1 から外す
            loss_aux = ((pa - aux_t.float() * 10.0).abs() * l1m).sum() / l1m.sum().clamp(min=1.0)   # 位置は 10 倍(dm)で L1
            total = loss + a.aux_weight * loss_aux
            aux_losses.append(loss_aux.item())
            if a.aux_contact > 0:
                cm = aux_m[:, OFF_C]
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    pa[:, OFF_C], aux_t[:, OFF_C].float(), pos_weight=torch.tensor(a.aux_pos_weight, device=pa.device), reduction="none")
                loss_con = (bce * cm).sum() / cm.sum().clamp(min=1.0)
                total = total + a.aux_contact * loss_con
                con_losses.append(loss_con.item())
        if dpo_aw is not None and step % a.dpo_every == 0:
            jd = dpo_start + drng.integers(0, len(dpo_aw), a.dpo_batch)
            d_ids, d_attn, d_pv, d_lab, d_prop, d_tgt, _vm_, _at_, _am_ = build_batch(jd)
            with torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
                o_d = vla(input_ids=d_ids, attention_mask=d_attn, pixel_values=d_pv, labels=d_lab,
                          output_hidden_states=True, proprio=d_prop, proprio_projector=pp)
            m_d = get_current_action_mask(d_lab[:, 1:]) | get_next_actions_mask(d_lab[:, 1:])
            p_d = ah.predict_action(o_d.hidden_states[-1][:, NUM_PATCHES:-1][m_d].reshape(len(jd), N_ACT, -1).float())
            with torch.no_grad(), vla.disable_adapter(), torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
                o_r = vla(input_ids=d_ids, attention_mask=d_attn, pixel_values=d_pv, labels=d_lab,
                          output_hidden_states=True, proprio=d_prop, proprio_projector=pp_ref)
            with torch.no_grad():
                p_r = ah_ref.predict_action(o_r.hidden_states[-1][:, NUM_PATCHES:-1][m_d].reshape(len(jd), N_ACT, -1).float())
            a_w = dpo_aw[jd - dpo_start].to(dev)
            a_l = d_tgt.float() if a.dpo_loser == "data" else p_r.detach().float()
            _dl = lambda P_, A_: (P_.float() - A_).abs().mean(dim=(1, 2))
            logit = a.dpo_beta * ((_dl(p_r, a_w) - _dl(p_d, a_w)) - (_dl(p_r, a_l) - _dl(p_d, a_l)))
            loss_dpo = torch.nn.functional.softplus(-logit).mean()
            total = total + a.dpo_weight * loss_dpo
            dpo_losses.append(loss_dpo.item()); dpo_accs.append(float((logit > 0).float().mean().item()))
            with torch.no_grad():   # 方策→先生 / 方策→参照 / 参照→先生(先生へどれだけ寄ったか、参照からどれだけ動いたか)
                dpo_dist.append((float(_dl(p_d, a_w).mean()), float(_dl(p_d, p_r).mean()), float(_dl(p_r, a_w).mean())))
        (total / a.accum).backward()
        losses.append(loss.item())
        # ★ 勾配累積。batch=1 のままだと実効バッチが原典の 1/64 になる。
        if step % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if _AUX["net"] is not None:
                torch.nn.utils.clip_grad_norm_(_AUX["net"].parameters(), 1.0)
                _AUX["opt"].step(); _AUX["opt"].zero_grad(set_to_none=True)
        if step % 20 == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step}/{n_steps}  loss {np.mean(losses[-20:]):.4f}  "
                  + (f"aux {np.mean(aux_losses[-20:]):.3f}  " if aux_losses else "")
                  + (f"con {np.mean(con_losses[-20:]):.3f}  " if con_losses else "")
                  + ((f"dpo {np.mean(dpo_losses[-20:]):.3f} acc {np.mean(dpo_accs[-20:]):.2f}  " if a.dpo_loser == "data" else
                      # ★ 負け側 = 参照の出力のとき logit は |方策−参照| の分だけ常に正になり acc は意味を持たない → 先生への寄り(1 − πw/rw)を出す
                      f"dpo {np.mean(dpo_losses[-20:]):.3f} 寄り {1 - np.mean([d[0] for d in dpo_dist[-20:]]) / max(np.mean([d[2] for d in dpo_dist[-20:]]), 1e-6):+.3f}  ") if dpo_losses else "")
                  + ("πw {:.3f} πr {:.3f} rw {:.3f}  ".format(*np.mean(dpo_dist[-20:], axis=0)) if dpo_dist else "")
                  +
                  f"{el/(step-start):.2f}秒/step  残り {(n_steps-step)*el/(step-start)/60:.0f}分", flush=True)
        if a.bench and step >= a.bench:
            print(f"★ ベンチ完了 {el/step:.2f}秒/step → {a.steps} step で "
                  f"{a.steps*el/step/3600:.1f}時間", flush=True)
            return 0
        if step % a.save_every == 0:
            if dpo_hw is not None:
                _dpo_holdout_eval(step)
            save_adapter(vla, ah, pp, out / f"ckpt_{step}")
            _run_ckpt_hook(out / f"ckpt_{step}", step, n_steps)
        if resume_dir and resume_every and step % resume_every == 0 and step < n_steps:
            save_resume_point(resume_dir, vla, ah, pp, opt, rng, arng, step, n_main, n_drawn_anchor, a)
            _run_resume_hook(resume_dir, step)
        elif resume_dir and step % a.accum == 0 and step < n_steps and _save_now_requested():
            # ★ 09/30 box は起動から 12 時間で必ず止まる(延長できない)。止まる前に oft_gpu/deadline_guard.sh が合図を置いたら、
            #   勾配累積の切れ目で再開点を書いて push する(最後の定時の再開点から止まるまでの最大 42 分を失わない)
            save_resume_point(resume_dir, vla, ah, pp, opt, rng, arng, step, n_main, n_drawn_anchor, a)
            _run_resume_hook(resume_dir, step)
            _clear_save_now()
            print(f"★ 止まる前の保存: step {step} の再開点を書いた(合図 {_save_now_flag()})", flush=True)
    save_adapter(vla, ah, pp, out / f"ckpt_{n_steps}")
    if a.save_opt:
        save_train_state(out / f"ckpt_{n_steps}", opt, rng, arng, n_steps, n_main, n_drawn_anchor, a)
    for _h in _CKPT_HOOKS:   # 途中 ckpt の HF 退避が終わるまで待つ(chain が run を消す前に)
        _h.wait()
    if n_anchor:
        tot = n_steps * a.batch
        print(f"★ 錨の実際の draw 数 {n_drawn_anchor} / {tot} = "
              f"{n_drawn_anchor/tot*100:.1f}%（指定 {a.self_frac*100:.0f}%）", flush=True)
    print("★ 学習完了。提出用に使うには merge_oft.py でマージすること", flush=True)
    return 0


_CKPT_HOOKS = []


def _strip_module(sd):
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def save_train_state(dst: Path, opt, rng, arng, step: int, n_main: int, n_drawn_anchor: int, a):
    """★ 09/30 続きから学習するための状態: AdamW(m, v)・抽出の乱数(本体と錨)・step・一致を確かめる設定。
    save_adapter の出力と同じディレクトリに置くと、そのまま --resume に渡せる。"""
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(opt.state_dict(), dst / "optimizer.pt")
    (dst / "trainer_state.json").write_text(json.dumps({
        "step": int(step), "n_main": int(n_main), "batch": a.batch, "accum": a.accum, "seed": a.seed, "lr": a.lr,
        "n_drawn_anchor": int(n_drawn_anchor), "rng": rng.bit_generator.state, "arng": arng.bit_generator.state,
        "data_sig": getattr(a, "data_sig", None)}))
    print(f"保存(続きから学習する状態) {dst} step {step}", flush=True)


def save_resume_point(dst: Path, vla, ah, pp, opt, rng, arng, step, n_main, n_drawn_anchor, a):
    """★ 09/30 途中の再開点(1 つだけ、上書き)。書き込み中に切れても前の再開点が残るよう .new に書いてから入れ替える。"""
    new = dst.with_name(dst.name + ".new")
    import shutil
    shutil.rmtree(new, ignore_errors=True)
    save_adapter(vla, ah, pp, new)
    save_train_state(new, opt, rng, arng, step, n_main, n_drawn_anchor, a)
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(new, dst)


def load_resume(src: Path, vla, ah, pp, opt, dev):
    """★ 09/30 --resume: LoRA・頭部・AdamW を src から戻し、trainer_state.json を返す(乱数と step は呼び出し側で戻す)。
    src が無く src.new だけある(入れ替えの途中で切れた)ときは .new を使う。"""
    if not (src / "trainer_state.json").exists() and (src.with_name(src.name + ".new") / "trainer_state.json").exists():
        src = src.with_name(src.name + ".new")
    st = json.loads((src / "trainer_state.json").read_text())
    from peft import set_peft_model_state_dict
    f = src / "adapter_model.safetensors"
    if f.exists():
        from safetensors.torch import load_file
        sd = load_file(str(f))
    else:
        sd = torch.load(src / "adapter_model.bin", map_location="cpu", weights_only=False)
    res = set_peft_model_state_dict(vla, sd)
    bad = list(getattr(res, "unexpected_keys", None) or [])
    if bad:
        raise SystemExit(f"★ --resume: アダプタの鍵が合わない(unexpected {len(bad)}: {bad[:3]})")
    ah.load_state_dict(_strip_module(torch.load(src / "action_head--150000_checkpoint.pt", map_location="cpu", weights_only=False)))
    pp.load_state_dict(_strip_module(torch.load(src / "proprio_projector--150000_checkpoint.pt", map_location="cpu", weights_only=False)))
    opt.load_state_dict(torch.load(src / "optimizer.pt", map_location=dev, weights_only=False))
    if (src / "aux_head.pt").exists():   # ★ 10/02 補助の頭は最初の step で作るので、そこで読む
        _AUX["pending"] = (torch.load(src / "aux_head.pt", map_location="cpu", weights_only=False),
                           torch.load(src / "aux_opt.pt", map_location=dev, weights_only=False) if (src / "aux_opt.pt").exists() else None)
    print(f"★ --resume {src}: step {st['step']} の LoRA・頭部・AdamW を戻した(アダプタ {len(sd)} 個)", flush=True)
    return st


def _save_now_flag() -> str:
    """★ 09/30 止まる前の保存の合図(oft_gpu/deadline_guard.sh が置く)。既定は $ROOT/.save_now。"""
    return os.environ.get("PARC_SAVE_NOW_FLAG") or os.path.join(os.environ.get("ROOT", "/work"), ".save_now")


def _save_now_requested() -> bool:
    try:
        return os.path.exists(_save_now_flag())
    except Exception:   # 合図の確認で学習を止めない
        return False


def _clear_save_now():
    try:
        os.remove(_save_now_flag())
    except OSError:
        pass


def _run_resume_hook(dst: Path, step: int):
    """★ 09/30(点検): PARC_RESUME_HOOK があれば再開点を書いた直後に背景で起動する(box では ~/data の data-push)。
    ~/data は push した分しか新しいインスタンスに戻らないので、押さないと再開点は枠切れで消えていた。学習は待たない。"""
    import subprocess
    hook = os.environ.get("PARC_RESUME_HOOK")
    if hook:
        subprocess.Popen([hook, str(dst), str(step)])


def _data_sig(data: Path):
    """★ 09/30(点検): 配合の同一性(GROUPS.json と各群の SELECT.json の中身の sha1)。--resume で n_main の一致だけでは
    「同じ本数の別の配合」を見分けられないので trainer_state に残して照合する。配合ディレクトリでなければ None。"""
    import hashlib
    g = Path(data) / "GROUPS.json"
    if not g.is_file():
        return None
    h = hashlib.sha1(g.read_bytes())
    for sub in sorted(json.loads(g.read_text())):
        s = Path(data) / sub / "SELECT.json"
        h.update(sub.encode())
        h.update(s.read_bytes() if s.is_file() else b"-")
    return h.hexdigest()[:16]


def _run_ckpt_hook(ck: Path, step: int, n_steps: int):
    """PARC_CKPT_HOOK があれば保存直後に背景で起動(HF へ送ってローカルを消す。box のディスクが小さいため)。学習は待たない。"""
    import os, subprocess
    hook = os.environ.get("PARC_CKPT_HOOK")
    if not hook:
        return
    _CKPT_HOOKS.append(subprocess.Popen([hook, str(ck), str(step), str(n_steps)]))


_AUX = {"net": None, "opt": None, "pending": None}


def _aux_init(hdim: int, out_dim: int, dev, lr: float) -> None:
    """★ 10/02 補助の頭(行動の頭と同じ内部表現の平均 → 指示の物・行き先・避ける物の位置)。fp32。最初の step で隠れ次元を見て作る。"""
    net = torch.nn.Sequential(torch.nn.Linear(hdim, 512), torch.nn.GELU(), torch.nn.Linear(512, out_dim)).to(dev).float()
    o = torch.optim.AdamW(net.parameters(), lr=lr)
    if _AUX["pending"] is not None:
        net.load_state_dict(_AUX["pending"][0])
        if _AUX["pending"][1] is not None:
            o.load_state_dict(_AUX["pending"][1])
        print("★ 補助の頭を再開点から戻した", flush=True)
    _AUX.update(net=net, opt=o, pending=None)
    print(f"★ 補助の頭を作った({hdim} → 512 → {out_dim})", flush=True)


def save_adapter(vla, ah, pp, dst: Path):
    """★ 途中保存は LoRA アダプタと頭部だけ。

    `merge_and_unload()` は **LoRA を破壊して学習を継続できなくする**ので
    ループの中では絶対に呼ばない（最初にこれを書いて事故る寸前だった）。
    マージは学習後に `merge_oft.py` で 1 回だけ行う。
    """
    dst.mkdir(parents=True, exist_ok=True)
    vla.save_pretrained(str(dst))                       # アダプタのみ（数十MB）
    torch.save(ah.state_dict(), dst / "action_head--150000_checkpoint.pt")
    torch.save(pp.state_dict(), dst / "proprio_projector--150000_checkpoint.pt")
    if _AUX["net"] is not None:   # ★ 10/02 補助の頭(本番では使わない。再開用)
        torch.save(_AUX["net"].state_dict(), dst / "aux_head.pt")
        torch.save(_AUX["opt"].state_dict(), dst / "aux_opt.pt")
    print(f"保存 {dst}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
