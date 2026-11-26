#!/bin/bash
# ★ 11/01 r3t2m3: T2 の続きの学習を、r3t2m 200k の最終から標準の学習率 2.5e-5(r3t2m・r3t1m・r3t3m と同じ)で。記録 records/2026-10-30/r3x.md。
#   ユーザーの指示: r3t2m2 の 1.25e-5 は、T1 の r3t1ms(覚えきった π を平滑化した手本へ寄せる短い追加学習)の値を、
#   目的の違う T2(学習量が足りない = 同じ学習をもっと)にそのまま流用したもので、T2 としての根拠が無かった。
#   ユーザーの指示→ r3t2m2 の 1.25e-5 の 2.5 万 step は使わず、出発点は r3t2m2 と同じ r3t2m 200k の最終(R3T2M3_INIT で替えられる)。
#   2.5e-5・warmup 3.3%・cosine で R3T2M3_STEPS(既定 100000)。配合・物差しは r3t2m2 と同じ(配合と memE の一覧を写す)。評価レーンは 8471。
#   r3t2m2 の学習レーンが動いていれば止める(ckpt_25000 は残し、評価レーンは 25k の memE・memG を測り終えるまで残す = 1.25e-5 の比べの材料)。
#   セッションをまたぐ: R3_END_BY(上限の 45 分前)で再開点 ~/data/parc/resume_r3/r3t2m3 → 次のセッションで同じ TAG で続ける。HF への退避は切る(HF_MODELS_USER は満杯)。
#   usage: setsid nohup bash ~/r3x/launch_r3t2m3.sh >> ~/data/parc/r3t2m3.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; INIT=${R3T2M3_INIT:-/work/pi/runs/pi_r3t2m/checkpoint}
say() { echo "$(date '+%m/%d %H:%M') launch_r3t2m3: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
pid_of() { local p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$1"*) echo "${p#/proc/}"; return 0;; esac; done; return 1; }
pid_of "--out /work/pi/runs/pi_r3t2m3 " > /dev/null && { say "★ 既に r3t2m3 の学習が動いている"; exit 1; }
[ -f "$K/oft_gpu/r3_pi_v2.sh" ] && grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi_v2.sh" || { say "★ $K/oft_gpu/r3_pi_v2.sh が無い"; exit 1; }
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2700 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない → 起動しない"; exit 1; }
[ -f "$INIT/model.safetensors" ] || { say "★ 出発点 $INIT に重みが無い"; exit 1; }
# r3t2m2 の学習レーンが動いていれば止める(学習器の PGID = 学習レーンの bash。environ で LANE=train・TAG=r3t2m2 を確かめる)
if tp=$(pid_of "--out /work/pi/runs/pi_r3t2m2 "); then
  pg=$(ps -o pgid= -p "$tp" | tr -d ' ')
  envs=$(tr '\0' '\n' < "/proc/$pg/environ" 2>/dev/null)
  if [ -n "$pg" ] && [ "$pg" != "$(ps -o pgid= -p $$ | tr -d ' ')" ] && grep -qx LANE=train <<< "$envs" && grep -qx TAG=r3t2m2 <<< "$envs"; then
    say "r3t2m2 の学習レーンを止める(PGID $pg、学習器 $tp)"; kill -TERM -- "-$pg"; sleep 20
    [ -n "$(ps -eo pgid=,stat= | awk -v g="$pg" '$1==g && $2 !~ /^Z/')" ] && { kill -KILL -- "-$pg"; sleep 5; }
  else
    say "★ r3t2m2 の学習レーンの PGID $pg を確かめられない → 止めずに抜ける"; exit 1
  fi
fi
[ -d /work/mix_r3_r3t2m3 ] || cp -a /work/mix_r3_r3t2m2 /work/mix_r3_r3t2m3 || { say "★ 配合を写せない"; exit 1; }
[ -s "$P/r3t2m3_memE.txt" ] || cp "$P/r3t2m2_memE.txt" "$P/r3t2m3_memE.txt"
until [ "$(gpu_free)" -ge "${R3T2M3_GPU_MIB:-21000}" ]; do sleep 10; done
ENVS="TAG=r3t2m3 R3_SOURCES=none R3_NO_GEN=1 R3_POLICY_INIT=$INIT R3_STEPS=${R3T2M3_STEPS:-100000} R3_LR=${R3T2M3_LR:-2.5e-5} R3_CKPT_EVERY=${R3T2M3_CKPT:-25000} R3_HF_EVERY=${R3T2M3_HF:-1000000000} R3_EVAL_SETS='memE memG' R3_BASE_SETS='' R3_PORT0=8471 R3_EVAL_PAR=1 R3_JERK_DROP=0 R3_RULER_INIT_MIN=0 PARC_REC_JOINT=1"   # ★ 1 行で
say "起動(GPU の空き $(gpu_free) MiB): $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m3_train.log" 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=eval $ENVS R3_EVAL_UNTIL=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m3_eval.log" 2>&1 < /dev/null &
say "R3T2M3_LAUNCHED"
