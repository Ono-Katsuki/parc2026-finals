#!/bin/bash
# ★ 11/01 r3t2m2: T2 の r3t2m を 200k の最終から続けて学習する。記録 records/2026-10-30/r3x.md。
#   ユーザーの指示→ T2 はまだ上げ切れていない(memG 50k 274 → 100k 285 → 150k 298、
#   手本のある課題 90.5% vs T1 96%、1 課題の学習点は T1 の約半分)→ DAgger より先に学習量(ユーザーの指示)。
#   出発点 = /work/pi/runs/pi_r3t2m/checkpoint(200k、学習率は 0 まで下がりきった)→ 新しい学習率の周期(既定 1.25e-5 から cosine で 0)で R3T2M2_STEPS(既定 100000)。
#   配合 = r3t2m と同じ(/work/mix_r3_r3t2m を写す = 平滑化した手本 dgte_t2sm)。物差し = r3t2m と同じ 400 課題(memE・memG)、評価レーンは 8470〜(r3t2m の評価レーン 8460 と重ねない)。
#   r3_pi.sh は動いているレーンがあるので書き換えず、出発点を差し替えられる版 r3_pi_v2.sh(R3_POLICY_INIT)で起こす。
#   セッションをまたぐ: R3_END_BY(セッションの上限の 45 分前)で再開点 ~/data/parc/resume_r3/r3t2m2 を書いて抜ける → 次のセッションで同じ TAG で続ける。
#   usage: setsid nohup bash ~/r3x/launch_r3t2m2.sh >> ~/data/parc/r3t2m2.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit
say() { echo "$(date '+%m/%d %H:%M') launch_r3t2m2: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *"TAG=r3t2m2 "*r3_pi*) say "★ 既に r3t2m2 のレーンが動いている: ${p#/proc/}"; exit 1;; esac; done
INIT=/work/pi/runs/pi_r3t2m/checkpoint
[ -f "$INIT/model.safetensors" ] || [ -d "$P/resume_r3/r3t2m2" ] || { say "★ 出発点 $INIT も再開点も無い"; exit 1; }
[ -f "$K/oft_gpu/r3_pi_v2.sh" ] && grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi_v2.sh" || { say "★ $K/oft_gpu/r3_pi_v2.sh が無い"; exit 1; }
[ -d /work/mix_r3_r3t2m2 ] || cp -a /work/mix_r3_r3t2m /work/mix_r3_r3t2m2 || { say "★ 配合を写せない"; exit 1; }
[ -s /work/mix_r3_r3t2m2/GROUPS.json ] || { say "★ /work/mix_r3_r3t2m2/GROUPS.json が無い"; exit 1; }
[ -s "$P/r3t2m2_memE.txt" ] || cp "$P/r3t2m_memE.txt" "$P/r3t2m2_memE.txt"
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2700 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない → 起動しない"; exit 1; }
say "待機: GPU の空き ${R3T2M2_GPU_MIB:-26000} MiB(いま $(gpu_free))・締め切り $(date -u -d @"$R3_END_BY" '+%H:%M UTC')"
until [ "$(gpu_free)" -ge "${R3T2M2_GPU_MIB:-26000}" ]; do
  [ "$(date +%s)" -ge $((R3_END_BY - 3600)) ] && { say "★ 締め切りの 1 時間前まで GPU が空かない → 起動しない"; exit 1; }
  sleep 120
done
ENVS="TAG=r3t2m2 R3_SOURCES=none R3_NO_GEN=1 R3_POLICY_INIT=$INIT R3_STEPS=${R3T2M2_STEPS:-100000} R3_LR=${R3T2M2_LR:-1.25e-5} R3_CKPT_EVERY=${R3T2M2_CKPT:-25000} R3_HF_EVERY=${R3T2M2_HF:-50000} R3_EVAL_SETS='memE memG' R3_BASE_SETS='' R3_PORT0=8470 R3_EVAL_PAR=1 R3_JERK_DROP=0 R3_RULER_INIT_MIN=0 PARC_REC_JOINT=1"   # ★ 1 行で(改行は bash -c の中でコマンドの区切りになる)
say "起動: $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m2_train.log" 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=eval $ENVS R3_EVAL_UNTIL=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m2_eval.log" 2>&1 < /dev/null &
sleep 30; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *"TAG=r3t2m2 "*) say "  ${p#/proc/} ${a:0:100}";; esac; done
say "R3T2M2_LAUNCHED"
