#!/bin/bash
# π₀.₅ の SFT 掃引。1 条件ごとに 学習 → holdout 評価 → 後片付け までを通す。
#
# 仮説：教師が得意な領域をさらに強めれば、より良い教師データが作れる。
# 測るのは教師自身のスコアではなく、**生成されるデータの質**（成功率・衝突・jerk）。
#
# ★ holdout 40 タスクはベース π₀.₅ の実測が同じ seed でプールに入っているので、
#   ベースの測り直しは不要。同一タスク・同一 seed の対応比較になる。
# ★ チェックポイントは 7.5GB。評価が終わったら即消す（--save-full は評価に必須）。
# ★ 学習と収集は同時に走らせない。24GB でどちらも MPS を使う。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"

export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
BASE_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy"
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# ★ チェックポイント側に hf_cache は無い。tokenizer 等はベース側を見に行かせる
export PARC_CACHE="$HFC"
export PARC_SEED0=42
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/sft_holdout.txt"

RESULTS="work/evalcfg/sft_sweep_results.txt"
FLOOR_GB=20   # チェックポイント 7.5GB を置くので収集より高めに取る

cycle_or_stop () { cycle "$@" || { echo "★ 掃引を中断する"; exit 1; }; }

cycle () {  # $1=タグ  以降=train_sft_pi05.py への引数
  local tag="$1"; shift
  local run="work/sft_runs/${tag}"
  local ev="work/sft_eval/${tag}"

  if [ -d "$ev" ] && [ "$(ls -1 "$ev" 2>/dev/null | wc -l)" -ge 40 ]; then
    echo "=== ${tag} は評価済み。飛ばす ==="; return 0
  fi
  local free; free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if [ "$free" -lt "$FLOOR_GB" ]; then
    echo "★ 空き ${free}GB が下限 ${FLOOR_GB}GB 未満。掃引を止める"; return 1
  fi

  echo "=== ${tag} 学習開始 $(date '+%m/%d %H:%M:%S') ==="
  echo "    引数: $*"
  ./venv/bin/python work/train_sft_pi05.py --out "$run" --save-full "$@" \
    > "work/sft_runs/${tag}.train.log" 2>&1 || { echo "★ ${tag} 学習が失敗"; return 0; }

  echo "=== ${tag} 評価開始 $(date '+%m/%d %H:%M:%S') ==="
  PARC_POLICY="${run}/checkpoint" PARC_OUT="$ev" \
    ./venv/bin/python work/collect_dpo.py 4 40 \
    > "work/sft_runs/${tag}.eval.log" 2>&1 || echo "★ ${tag} 評価が異常終了（途中まで集計する）"

  {
    echo "### ${tag}  $(date '+%m/%d %H:%M:%S')"
    echo "    引数: $*"
    ./venv/bin/python work/summarize_sft_eval.py "$ev" 2>&1
    echo
  } | tee -a "$RESULTS"

  # ★ 評価が成立していないのにチェックポイントを消すと、2時間の学習が丸ごと消える
  #   （前処理器の設定が無くて評価が 1 分で落ちた回で実際にやってしまった）。
  #   npz が十分に出ているときだけ消す。
  local got; got=$(ls -1 "$ev"/*.npz 2>/dev/null | wc -l | tr -d ' ')
  if [ "${got:-0}" -ge 40 ]; then
    rm -rf "${run}/checkpoint"   # 7.5GB。設定は残るので同じ条件で作り直せる
  else
    echo "★ ${tag} は評価 npz が ${got} 件しか無い。チェックポイントを残して掃引を止める"
    return 1
  fi
  echo "=== ${tag} 完了・チェックポイント削除 $(date '+%m/%d %H:%M:%S') ==="
}

mkdir -p work/sft_runs work/sft_eval

# ── 第6段：最適化も公式に合わせた上で step を伸ばす ──────────────────
#
#  監査で出た公式との相違を全部直した:
#   ① β2 0.999 → 0.95（π₀.₅ の preset）
#   ② 定数LR → warmup 3.3% + cosine 減衰（公式は 30,000 step に warmup 1,000）
#      定数LRは「Adam 状態が冷えた初期に最大 LR を当てる」形で、実効総更新量も約2倍だった
#   ③ 既に直済み: 境界サンプリング / 末尾の水増しマスク
#
#  ★ expert 面は保存往復で bf16 に丸められる（config.dtype='bfloat16'）。
#    分解能 0.39% 未満の学習増分は評価時に消えるので、**小さく動かす学習は原理的に無意味**。
#    LR は公式ピーク 2.5e-5 を使い、warmup+cosine で総更新量を抑えたぶん step で稼ぐ。
#
#  比較相手は常にベース π₀.₅（holdout 40: 成功 80.0% / 衝突 11.2% / jerk 572）。
#  ただし評価の分解能は ±6〜7pt（監査）。それ未満の差は読まない。

cycle_or_stop opt_lr2.5e-5_1000 --lr 2.5e-5 --surface expert --steps 1000 \
  --category "Robot Initial States"
cycle_or_stop opt_lr2.5e-5_3000 --lr 2.5e-5 --surface expert --steps 3000 \
  --category "Robot Initial States"
cycle_or_stop opt_lr2.5e-5_10000 --lr 2.5e-5 --surface expert --steps 10000 \
  --category "Robot Initial States"

echo "=== 第6段 終了 $(date '+%m/%d %H:%M:%S') ==="
