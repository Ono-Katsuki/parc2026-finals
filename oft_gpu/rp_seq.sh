#!/bin/bash
# Pod の直列実行器(2026-09-07)。★ チェーンの log は u50(公式評価)で途切れて裏で走り続けることがあるので、
#   完了判定は「runpod_train_f5.sh のプロセス無し」+ 結果ファイル。tier1 の json が無ければ du<155GB のときだけ再実行(u50 だけ走る)。
#   順: t1balb の tier1 補完 → balb → risonly(RIS 単独、仮説の切り分け) → Track1 プール再生成
set -uo pipefail
ROOT=/workspace/parc; P=$ROOT/state; L=$P/logs/seq.log
say() { echo "$(date '+%m/%d %H:%M') $*" >> "$L"; }
run_chain() { ( export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p"); eval "$2"; cd $ROOT; setsid bash kit/oft_gpu/runpod_train_f5.sh >> "$P/train_$1.log" 2>&1 < /dev/null ); sleep 90; }
wait_chain() { while pgrep -f "runpod_train_f5.sh" >/dev/null; do sleep 120; done; }
tier1_ok() { [ -f "$P/results/tier1_sub_$1_track1.json" ] && [ -f "$P/results/tier1_sub_$1_track2.json" ]; }
tier1_fix() { local try; for try in 1 2; do tier1_ok "$1" && { say "$1 tier1 OK"; return 0; }
  local u; u=$(du -sBG /workspace | cut -f1 | tr -d G); [ "$u" -ge 155 ] && { say "$1 tier1: du ${u}G で見送り"; return 1; }
  say "$1 tier1 再実行 try $try (du ${u}G)"; run_chain "$1" "$2"; wait_chain; done; tier1_ok "$1"; }
E_T1BALB=$(grep -a "^export HF_PAYLOAD" $ROOT/train_t1balb_launch2.sh)
E_BALB="$(grep -a "^export HF_PAYLOAD" $ROOT/train_balb_launch2.sh) KEEP_COLLECT_SERVERS=1"
E_RIS='export HF_PAYLOAD=katsukiono/parc2026-box LEG=risonly BAL_CATS="Robot Initial States" BAL_CAP=4000 BAL_SOURCES="pool_pi05" BAL_MIX_EXTRA="--jerk-drop 0 --max-dup 1" BATCH=4 ACCUM=16 BAL_STEPS=36000 BAL_SAVE_EVERY=9000 BAL_EVAL_STEPS="18000 36000" BAL_EVAL_PAR=1 EVAL_PORT0=8160 KEEP_COLLECT_SERVERS=1'
say "seq 開始"; wait_chain
say "1) t1balb tier1 補完"; tier1_fix t1balb "$E_T1BALB"
say "2) balb 開始"; run_chain balb "$E_BALB"; wait_chain; say "balb チェーン終了"; tier1_fix balb "$E_BALB"
say "3) risonly 開始"; run_chain risonly "$E_RIS"; wait_chain; say "risonly チェーン終了"; tier1_fix risonly "$E_RIS"
say "4) Track1 プール再生成"; (cd $ROOT && bash make_t1_pools2.sh > $P/make_t1_pools2.log 2>&1)
say "SEQ_DONE"
