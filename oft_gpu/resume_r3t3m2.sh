#!/bin/bash
# ★ 11/02 次の箱で r3t3m2(T3 の暗記 π: r3t3m 40k から 2.5e-5 で 100k step、11/01 15:52 UTC 起動)を再開点 ~/data/parc/resume_r3/r3t3m2 から続ける。
#   記録 records/2026-10-30/r3x.md「次の箱」。ユーザーの指示= T3 は r3t3m 系一本。
#   配合: r3t3m_data.sh で /work/mix_r3_r3t3m2 を作り直す(11/02 の縁つまみ pool_t3g1101_rim1a/rim1b/rim2a・本 pool_t3g1101_book1* も拾う)。
#   PARC_INSTR_FIX を付ける(前の箱と同じ)。--policy は素の π(R3_POLICY_INIT なし: 学習面だけが再開点から戻る)。評価レーンは eval_r3t3m_box.sh(R3T3M_TAG=r3t3m2)。
#   前提: ~/r3_boot3.sh で kit_overlay_1102 まで重ねてあること。
#   usage: setsid nohup bash ~/r3x/resume_r3t3m2.sh >> ~/data/parc/r3t3m2.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit
say() { echo "$(date '+%m/%d %H:%M') resume_r3t3m2: $*"; }
running() { local p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$1"*) return 0;; esac; done; return 1; }
running "TAG=r3t3m2 " && { say "★ 既に r3t3m2 のレーンが動いている"; exit 1; }
[ -d "$P/resume_r3/r3t3m2" ] && [ -n "$(ls -A "$P/resume_r3/r3t3m2" 2>/dev/null)" ] || { say "★ 再開点 $P/resume_r3/r3t3m2 が無い(data-pull 済みか)"; exit 1; }
[ -f "$K/oft_gpu/r3_pi_v2.sh" ] && grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi_v2.sh" && grep -q GROUPS.json "$K/oft_gpu/r3_pi_v2.sh" || { say "★ $K/oft_gpu/r3_pi_v2.sh が無いか古い(kit_overlay_1102 を重ねたか)"; exit 1; }
[ -s "$K/work/evalcfg/r3_instr_fix.json" ] || { say "★ $K/work/evalcfg/r3_instr_fix.json が無い"; exit 1; }
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2400 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない → 起動しない"; exit 1; }
if [ ! -s /work/mix_r3_r3t3m2/GROUPS.json ]; then
  say "配合を作る(/work/mix_r3_r3t3m2)"
  R3T3M_MIX=/work/mix_r3_r3t3m2 bash ~/r3x/r3t3m_data.sh || { say "★ 配合の作成に失敗"; exit 1; }
fi
[ -s /work/mix_r3_r3t3m2/GROUPS.json ] || { say "★ /work/mix_r3_r3t3m2/GROUPS.json が無い"; exit 1; }
[ -f "$K/finals_pi/model_weights/policy/model.safetensors" ] || rm -f "$P/stamps/p00_r3_prep"
ENVS="TAG=r3t3m2 R3_SOURCES=none R3_NO_GEN=1 R3_STEPS=${R3T3M2_STEPS:-100000} R3_LR=${R3T3M2_LR:-2.5e-5} R3_CKPT_EVERY=${R3T3M2_CKPT:-10000} R3_HF_EVERY=1000000000 PARC_INSTR_FIX=$K/work/evalcfg/r3_instr_fix.json"   # ★ 1 行で
say "起動(締め切り $(date -u -d @"$R3_END_BY" '+%H:%M UTC')): $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t3m2_train.log" 2>&1 < /dev/null &
sleep 300   # 学習が GPU に載ってから評価レーン
R3T3M_TAG=r3t3m2 R3T3M_EVAL_GPU_MIB=${R3T3M2_EVAL_GPU_MIB:-14000} setsid nohup bash ~/r3x/eval_r3t3m_box.sh >> "$P/r3t3m2_eval.log" 2>&1 < /dev/null &
say "RESUME_R3T3M2_LAUNCHED(評価レーン $!)"
