#!/bin/bash
# ★ 11/01 r3t3m2: T3 の r3t3m(T3 の手本を全部覚えた π)を 40k の最終から、増えた手本(d6・dz2・d7m・d8)を足した配合で続けて学習する。記録 records/2026-10-30/r3x.md。
#   ユーザーの指示(T3 の LB は OFT で 0/8 を 2 回・R2 の最終も 0.000)→ T3 は OFT と比べず r3t3m 一本。
#   r3t3m の 40k は配合 846k 点(batch 8 で 1 周 105.8k step)の 0.38 周しか見ていない(T1 の r3t1m は 1 課題 約 430 点で 96%)。
#   出発点 = /work/pi/runs/pi_r3t3m/checkpoint(40k、学習率は 0 まで下がりきった)→ 新しい学習率の周期(既定 2.5e-5 = r3t3m と同じ)で R3T3M2_STEPS(既定 100000)。
#   配合 = r3t3m_data.sh を /work/mix_r3_r3t3m2 に作り直す(群 t3grid 1・t3r2 3・t3lang 6)。PARC_INSTR_FIX を付ける(R2 の T3 プールの切れた指示文。r3t3m は付けていなかった)。
#   順番: 配合を先に作る → r3t3m の学習器が抜けて checkpoint が書けたらすぐ GPU を取る(空き R3T3M2_GPU_MIB、既定 21500)
#     → 10 分後に T2 の練習の 2 本目の門(~/data/parc/dag_t2_more)を開ける → r3t3m の評価レーンが終わったら r3t3m2 の評価レーン(eval_r3t3m_box.sh、R3T3M_TAG=r3t3m2)。
#   セッションをまたぐ: R3_END_BY(既定 上限の 40 分前 = r3t2m2 の 5 分後。/work/.save_now の取り合いを避ける)で再開点 ~/data/parc/resume_r3/r3t3m2 を書いて抜ける。
#   HF への退避は切る(HF_MODELS_USER は満杯。評価に使う ckpt は /work、要るものは後で katsukiono へ)。
#   usage: setsid nohup bash ~/r3x/launch_r3t3m2.sh >> ~/data/parc/r3t3m2.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; INIT=/work/pi/runs/pi_r3t3m/checkpoint
say() { echo "$(date '+%m/%d %H:%M') launch_r3t3m2: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
running() { local p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$1"*) return 0;; esac; done; return 1; }
running "TAG=r3t3m2 " && { say "★ 既に r3t3m2 のレーンが動いている"; exit 1; }
[ -f "$K/oft_gpu/r3_pi_v2.sh" ] && grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi_v2.sh" && grep -q GROUPS.json "$K/oft_gpu/r3_pi_v2.sh" || { say "★ $K/oft_gpu/r3_pi_v2.sh が無いか古い"; exit 1; }
[ -s "$K/work/evalcfg/r3_instr_fix.json" ] || { say "★ $K/work/evalcfg/r3_instr_fix.json が無い"; exit 1; }
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2400 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない → 起動しない"; exit 1; }
say "配合を作る(/work/mix_r3_r3t3m2)・締め切り $(date -u -d @"$R3_END_BY" '+%H:%M UTC')"
R3T3M_MIX=/work/mix_r3_r3t3m2 bash ~/r3x/r3t3m_data.sh || { say "★ 配合の作成に失敗"; exit 1; }
[ -s /work/mix_r3_r3t3m2/GROUPS.json ] || { say "★ /work/mix_r3_r3t3m2/GROUPS.json が無い"; exit 1; }
say "待機: r3t3m の学習の終わり($INIT)"
while running "--out /work/pi/runs/pi_r3t3m " || [ ! -f "$INIT/model.safetensors" ]; do
  [ "$(date +%s)" -ge $((R3_END_BY - 3600)) ] && { say "★ 締め切りの 1 時間前まで r3t3m が終わらない → 起動しない"; exit 1; }
  sleep 20
done
sleep 30   # checkpoint の書き終わり
until [ "$(gpu_free)" -ge "${R3T3M2_GPU_MIB:-21500}" ]; do
  [ "$(date +%s)" -ge $((R3_END_BY - 3600)) ] && { say "★ 締め切りの 1 時間前まで GPU が空かない → 起動しない"; exit 1; }
  sleep 20
done
ENVS="TAG=r3t3m2 R3_SOURCES=none R3_NO_GEN=1 R3_POLICY_INIT=$INIT R3_STEPS=${R3T3M2_STEPS:-100000} R3_LR=${R3T3M2_LR:-2.5e-5} R3_CKPT_EVERY=${R3T3M2_CKPT:-10000} R3_HF_EVERY=${R3T3M2_HF:-1000000000} PARC_INSTR_FIX=$K/work/evalcfg/r3_instr_fix.json"   # ★ 1 行で
say "起動(GPU の空き $(gpu_free) MiB): $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t3m2_train.log" 2>&1 < /dev/null &
sleep 600
say "学習の GPU が載った(空き $(gpu_free) MiB)→ T2 の練習の 2 本目の門を開ける"
touch "$P/dag_t2_more"
say "待機: r3t3m の評価レーンの終わり(R3T3M_EVAL_DONE)"
until grep -q R3T3M_EVAL_DONE "$P/r3t3m_eval.log" 2>/dev/null; do [ "$(date +%s)" -ge "$R3_END_BY" ] && { say "締め切り → r3t3m2 の評価レーンは起こさない"; exit 0; }; sleep 120; done
R3T3M_TAG=r3t3m2 R3T3M_EVAL_GPU_MIB=${R3T3M2_EVAL_GPU_MIB:-14000} setsid nohup bash ~/r3x/eval_r3t3m_box.sh >> "$P/r3t3m2_eval.log" 2>&1 < /dev/null &
say "R3T3M2_LAUNCHED(評価レーン $!)"
