#!/bin/bash
# exw4 を Light Conditions 300 タスク（seed 42-45 / 1,200 対）で測る。
#
# なぜこちらの方が強い検証になるか：
#  ① リークが無い   学習は Robot Initial States だけで回した。Light は一度も使っていない
#  ② ベースが無料   プールに seed 42-45 の実測が既に入っている。追加の収集は生徒側だけ
#  ③ 選択バイアスが無い  holdout 40 は「ベースが1回でも成功したタスク」から抽選されていて
#     ベース 80.0% はその条件付けの結果だった。こちらは母集団そのまま（ベース 60.6%）
#  ④ 標本が 7.5 倍   160 対 → 1,200 対
#
# ★ 8 seed 評価が終わるまで待つ。MPS は同時に使えない。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
LOG=work/evalcfg/light.log

while pgrep -f "run_confirm_exw4.sh" > /dev/null; do sleep 120; done
echo "=== Light 300 タスク評価 開始 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"

export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PARC_CACHE="$HFC"
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/light_confirm.txt"
export PARC_SEED0=42   # ★ プールのベース実測と同じ seed に揃える

# ★ 退避しておいたチェックポイント。掃引スクリプトの後片付けで消えない場所にある
PARC_POLICY="$HOME/dev/PARC2026_pre/work/sft_runs/exw4_keep" \
PARC_OUT=work/sft_eval/exw4_light300 \
  ./venv/bin/python work/collect_dpo.py 4 300 \
  > work/sft_runs/exw4_light300.log 2>&1 || echo "★ 異常終了（途中まで集計する）" >> "$LOG"

got=$(ls -1 work/sft_eval/exw4_light300/*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "=== 完了 npz ${got} 件 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"
