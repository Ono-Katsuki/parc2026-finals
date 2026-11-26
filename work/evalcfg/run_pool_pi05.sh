#!/bin/bash
# π₀.₅ で学習データを量産する（数日走る想定）。
#
# 狙い：生徒(OFT-avg)が弱く、教師(π₀.₅)が強いカテゴリだけを教師に作らせる。
#   Robot Initial States  π₀.₅ 62.5% vs OFT-avg 17.5%（同一10タスク・同一seedで実測）
#   Light Conditions      π₀.₅ 77.5% vs OFT-avg 47.5%
# ★ 前回の蒸留は Camera / Sensor Noise を厚くしたが、そこは教師のほうが下手だった。
#   既存 work/dpo_data 上でも π₀.₅ は Camera 58.9% / Sensor Noise 61.7% で最下位帯。
#
# ★ PARC_EVAL は立てない。評価セット170タスクは除外したまま収集する。
#   立てると学習データに評価タスクが混ざり、以後の評価が意味を失う。
# ★ タスク表はプール全体をシャッフル済み。途中で止めても偏りなく採れている。
# ★ 既に npz があるタスクは自動で飛ばすので、何度でも再開してよい。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
export PARC_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy"
export PARC_SEED0=42
export PARC_OUT="work/pool_pi05"
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 空きが尽きる前に止める。落ちてから気付くと数日ぶんが無駄になる。
FLOOR_GB=8
guard () {
  local free
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if [ "$free" -lt "$FLOOR_GB" ]; then
    echo "★ 空き ${free}GB が下限 ${FLOOR_GB}GB を切った。収集を止める $(date +%H:%M:%S)"
    return 1
  fi
  return 0
}

run () {  # $1=タスク表  $2=タスク数  $3=表示名
  export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/$1"
  # 落ちても拾い直す。既存 npz は飛ばすので同じ所を二度やらない。
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    guard || return 1
    echo "=== ${3} 開始（試行 ${attempt}） $(date '+%m/%d %H:%M:%S') ==="
    ./venv/bin/python work/collect_dpo.py 4 "$2" && { echo "=== ${3} 完了 $(date '+%m/%d %H:%M:%S') ==="; return 0; }
    echo "★ ${3} が異常終了。60秒後に再開する $(date '+%m/%d %H:%M:%S')"
    sleep 60
  done
  echo "★ ${3} は10回試して完了しなかった"
}

run pool_ris_tasks.txt   1456 "Robot Initial States"
run pool_light_tasks.txt 1091 "Light Conditions"
echo "=== 全収集終了 $(date '+%m/%d %H:%M:%S') ==="
