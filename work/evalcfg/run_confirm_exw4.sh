#!/bin/bash
# ベース seed46-49 の収集が終わったら、exw4 を作り直して **seed 42-49 の 8 seed 全部**で測る。
#
# なぜ 42-45 の既存 npz を再利用しないか：
#   exw4 のチェックポイントは掃引の後片付けで消してある。作り直した重みが
#   ビット一致する保証は無い（MPS）。**42-45 は旧重み・46-49 は新重み**という
#   混ざった比較になるくらいなら、8 seed とも新重みで測り直す方が安全。
#   ついでに「同じ seed で学習し直して同じ結果が出るか」の確認にもなる。
#
# 出来上がる標本：40タスク × 8seed = 320 対（現状 160 対）。
# 不一致対が 16 → 32 前後に増える見込みで、11:5 の比率が続けば p<0.05 に届く。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
LOG=work/evalcfg/confirm.log

while pgrep -f "run_seed_extend.sh" > /dev/null; do sleep 120; done
got=$(ls -1 work/base_seed46/*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "ベース seed46-49 は npz ${got} 件 $(date '+%m/%d %H:%M:%S')" >> "$LOG"
if [ "${got:-0}" -lt 40 ]; then
  echo "★ ベース側が揃っていない。確認走行を中止する" >> "$LOG"; exit 1
fi

export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PARC_CACHE="$HFC"
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/sft_holdout.txt"

RUN=work/sft_runs/exw4_confirm
echo "=== exw4 再学習 開始 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"
./venv/bin/python work/train_sft_pi05.py --out "$RUN" --save-full \
  --lr 2.5e-5 --surface expert --steps 1000 --exec-weight 4 \
  --category "Robot Initial States" \
  > "${RUN}.train.log" 2>&1 || { echo "★ 再学習が失敗" >> "$LOG"; exit 1; }

echo "=== 8 seed 評価 開始 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"
PARC_SEED0=42 PARC_POLICY="${RUN}/checkpoint" PARC_OUT=work/sft_eval/exw4_confirm8 \
  ./venv/bin/python work/collect_dpo.py 8 40 \
  > "${RUN}.eval.log" 2>&1 || echo "★ 評価が異常終了（途中まで集計する）" >> "$LOG"

got=$(ls -1 work/sft_eval/exw4_confirm8/*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "=== 評価完了 npz ${got} 件 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"
[ "${got:-0}" -ge 40 ] && rm -rf "${RUN}/checkpoint"
