#!/bin/bash
# f5x レグ(2026-09-07「最適配合」): f5 配合(dpo_data 全部 + pool_pi05 の RIS/Light 全部、π 教師のみ、均等化なし)に
#   π の Objects(pool_rp_pi_objects 869)/ Sensor(pool_rp_pi_noise 153 + pool_t2boost の Sensor 125)と
#   復帰データ(pool_kick_* 全 6 カテゴリ、1 周目 + 2 周目)を**上乗せ**。batch 4 × accum 16、36,000 step、評価 18k/27k/36k。
#   復帰データ 2 周目(KICK_RUN2_DONE)を待ってから着火。
set -uo pipefail
ROOT=/workspace/parc; P=$ROOT/state; L=$P/logs/seq.log
say() { echo "$(date '+%m/%d %H:%M') $*" >> "$L"; }
run_chain() { ( export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p"); eval "$2"; cd $ROOT; setsid bash kit/oft_gpu/runpod_train_f5.sh >> "$P/train_$1.log" 2>&1 < /dev/null ); sleep 90; }
wait_chain() { while pgrep -f "runpod_train_f5.sh" >/dev/null; do sleep 120; done; }
tier1_ok() { [ -f "$P/results/tier1_sub_$1_track1.json" ] && [ -f "$P/results/tier1_sub_$1_track2.json" ]; }
tier1_fix() { local try; for try in 1 2; do tier1_ok "$1" && { say "$1 tier1 OK"; return 0; }
  local u; u=$(du -sBG /workspace | cut -f1 | tr -d G); [ "$u" -ge 155 ] && { say "$1 tier1: du ${u}G で見送り"; return 1; }
  say "$1 tier1 再実行 try $try (du ${u}G)"; run_chain "$1" "$2"; wait_chain; done; tier1_ok "$1"; }
EX="pool_rp_pi_objects,pool_rp_pi_noise,pool_t2boost:Sensor Noise,pool_kick_camera,pool_kick_objects,pool_kick_noise,pool_kick_ris,pool_kick_background,pool_kick_light"
E_F5X="export HF_PAYLOAD=katsukiono/parc2026-box LEG=f5x MIX_LEG=f5 MIX_EXTRA=\"$EX\" BATCH=4 ACCUM=16 BAL_STEPS=36000 BAL_SAVE_EVERY=9000 BAL_EVAL_STEPS=\"18000 27000 36000\" BAL_EVAL_PAR=1 EVAL_PORT0=8170 KEEP_COLLECT_SERVERS=1"
until grep -q "SEQ_DONE" $L 2>/dev/null && grep -q "KICK_RUN2_DONE" $P/logs/kick_run.log 2>/dev/null; do sleep 120; done
wait_chain; say "4) f5x 開始"; run_chain f5x "$E_F5X"; wait_chain; say "f5x チェーン終了"; tier1_fix f5x "$E_F5X"
say "SEQ2_DONE"
