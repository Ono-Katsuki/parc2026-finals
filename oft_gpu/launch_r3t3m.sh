#!/bin/bash
# ★ 11/01 r3t3m: T3 の手本を全部 π に覚えさせる(r3_pi.sh の学習レーンだけ、TAG=r3t3m)。T1 の r3t1m・T2 の r3t2m の T3 版。記録 records/2026-10-30/r3x.md。
#   ユーザーの指示。OFT の T3(r3t3g)は 1 課題 1 万点が要る(被覆 69 課題で不足)、
#   π は T1 で 1 課題 約 430 点で手本ありの 96% → 格子 約 430 マスを覚えさせるなら π。
#   出発点 = 素の π(v044、finals_pi/model_weights/policy)・expert 面・batch 8・lr 2.5e-5(r3_pi.sh の既定)。配合 = r3t3m_data.sh(群 t3grid 1・t3r2 3・t3lang 6)。
#   待つ: GPU の空き R3T3M_GPU_MIB(既定 26000 = OFT の T3 の学習が終わるまで)。始める直前に配合を作り直す(深さ・直線の先生の最新を入れる)。
#   step: R3T3M_STEPS(既定 40000 = 格子 1 マス 約 750 点、0.5 秒/step で約 5.6h)。ckpt 10k ごと(評価は eval_r3t3m_box.sh)、HF は 20k ごと。
#   R3_END_BY(セッションの上限の 45 分前)で再開点を書いて抜ける → 次のセッションで同じ TAG のまま続ける。
#   ★ 事前の判定(結果を見る前に書く): g60(手本のあるマス × 学習外の init × 見た目 3 重ね)で素の π と対で。採用の基準は records に。
#   usage: setsid nohup bash ~/r3x/launch_r3t3m.sh >> ~/data/parc/r3t3m.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; KIT=/work/kit
say() { echo "$(date '+%m/%d %H:%M') launch_r3t3m: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *"--out /work/pi/runs/pi_r3t3m"*) say "★ 既に r3t3m の学習が動いている: ${p#/proc/}"; exit 1;; esac; done
grep -q 'GROUPS.json' "$KIT/oft_gpu/r3_pi.sh" || { say "★ kit の r3_pi.sh が古い"; exit 1; }
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2700 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない(OMNICAMPUS_SESSION_DEADLINE_CAP が無い)→ 起動しない"; exit 1; }
say "待機: GPU の空き ${R3T3M_GPU_MIB:-26000} MiB(いま $(gpu_free))・締め切り $(date -u -d @"$R3_END_BY" '+%H:%M UTC')"
until [ "$(gpu_free)" -ge "${R3T3M_GPU_MIB:-26000}" ]; do
  [ "$(date +%s)" -ge $((R3_END_BY - 3600)) ] && { say "★ 締め切りの 1 時間前まで GPU が空かない → 起動しない"; exit 1; }
  sleep 120
done
if [ "${R3T3M_REMIX:-1}" = 1 ] || [ ! -s /work/mix_r3_r3t3m/GROUPS.json ]; then   # 再開でも作り直す(/work は起動ごとに空・手本が増えていれば足す)
  say "配合を作り直す(深さ・直線の先生の最新)"; bash ~/r3x/r3t3m_data.sh || { say "★ 配合の作成に失敗"; exit 1; }
fi
[ -s /work/mix_r3_r3t3m/GROUPS.json ] || { say "★ /work/mix_r3_r3t3m/GROUPS.json が無い"; exit 1; }
[ -s "$P/r3t3m_g60.txt" ] || bash ~/r3x/r3t3m_ruler.sh
say "学習: r3_pi.sh LANE=train TAG=r3t3m R3_STEPS=${R3T3M_STEPS:-40000}"
cd /work && LANE=train TAG=r3t3m R3_SOURCES=none R3_NO_GEN=1 R3_STEPS=${R3T3M_STEPS:-40000} R3_CKPT_EVERY=${R3T3M_CKPT:-10000} R3_HF_EVERY=${R3T3M_HF:-20000} \
  R3_END_BY=$R3_END_BY bash /work/kit/oft_gpu/r3_pi.sh
say "R3T3M_TRAIN_LANE_END"
