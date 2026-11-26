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
  if [ "${got:-0}" -ge 30 ]; then
    rm -rf "${run}/checkpoint"   # 7.5GB。設定は残るので同じ条件で作り直せる
  else
    echo "★ ${tag} は評価 npz が ${got} 件しか無い。チェックポイントを残して掃引を止める"
    return 1
  fi
  echo "=== ${tag} 完了・チェックポイント削除 $(date '+%m/%d %H:%M:%S') ==="
}

mkdir -p work/sft_runs work/sft_eval

# ── 第4段：正しいパイプラインの上で探索する ─────────────────────────
#
#  第3段で境界サンプリングを直した結果:
#    lr5e-6  expert  −3.1 → +0.6pt（8勝8敗＝引き分け。負けが消えた）
#    lr2.5e-5 expert −4.4 → −2.5pt
#  出血は止まったが利益は出ていない。到達点は「ベースと区別が付かない」。
#
#  ★ ここまでの step 伸長は壊れたサンプルを増幅するだけで無意味だったが、
#    パイプラインが正しくなった今は初めて意味を持つ。引き分けの条件（lr5e-6）を
#    起点に、データ軸と step 軸を伸ばす。
#
#  1本目：難易度4-5。唯一まだ一度も動かしていない軸（3.3時間）
#  2・3本目：1,000（+0.6 実測済み）→ 3,000 → 10,000 の曲線

cycle_or_stop bnd_diff45_lr5e-6 --lr 5e-6 --surface expert --steps 1000 \
  --category "Robot Initial States" --difficulty 4,5
cycle_or_stop bnd_steps3000_lr5e-6 --lr 5e-6 --surface expert --steps 3000 \
  --category "Robot Initial States"
cycle_or_stop bnd_steps10000_lr5e-6 --lr 5e-6 --surface expert --steps 10000 \
  --category "Robot Initial States"

echo "=== 第4段 終了 $(date '+%m/%d %H:%M:%S') ==="
