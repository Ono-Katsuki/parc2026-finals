#!/bin/bash
# ★ 11/02 夜 r3t2m4(T2 の続き)の後始末。ユーザーは就寝。記録 records/2026-10-30/r3x.md。
#   (a) 学習が終わるとレーン(r3_pi.sh)が最終 ckpt の完全版(約 10GB)を HF に上げ始める → 止める。
#       HF の空きは提出 zip に回す。expert は見張り(launch_r3t2m4.sh)が上げ、expert 以外は 80k と同じなので完全版は要らない。
#   (b) 最終 ckpt の expert の退避(印 hfx_r3t2m4_<N>)を待つ。
#   (c) PACK_ONLY=1 pi_pack.sh: 提出 zip(G 版 = 固定ノイズ既定)を作り静的検査 → HF pi/r3/r3t2m4/sub_t2_r3t2m4c<N>_G.zip
#       (照合の段は memG を box で測っていないので飛ばす。評価は Mac)
#   (d) validate_submission.py の動的スモーク(/health・/reset・/act)。
#   usage: setsid nohup bash ~/r3x/t2m4/finish_r3t2m4.sh <N> >> ~/data/parc/finish_r3t2m4.log 2>&1 < /dev/null &
set -uo pipefail
N=$1; TAG=r3t2m4; P=$HOME/data/parc; ST=$P/stamps; RUN=/work/pi/runs/pi_$TAG; LL=$P/r3_lane_${TAG}_train.log
say() { echo "$(date -u '+%m/%d %H:%M:%S') finish_r3t2m4: $*"; }
kill_full_up() {  # レーンの hf_up(完全版の ckpt)だけを、コマンド行で確かめて PID で止める
  local p c
  for p in /proc/[0-9]*; do
    c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
    case "$c" in *upload_folder*"path_in_repo='pi/r3/$TAG/ckpt_"*) kill "${p#/proc/}" 2>/dev/null && say "完全版の HF 退避を止めた(pid ${p#/proc/})";; esac
  done
}
say "待つ: 学習の終わり(step $N)"
until grep -a -q -E "R3_TRAIN_DONE|学習が終わっていない" "$LL" 2>/dev/null; do kill_full_up; sleep 2; done
for _ in $(seq 1 30); do kill_full_up; sleep 2; done
grep -a -E "学習完了|学習が終わっていない|R3_TRAIN_DONE" "$LL" | tail -2
[ -f "$RUN/checkpoint/model.safetensors" ] || { say "★ 最終 ckpt が無い(締め切りで止まった?)→ zip は作らない"; exit 1; }
say "待つ: 最終 ckpt の expert の HF 退避"
for _ in $(seq 1 60); do [ -f "$ST/hfx_${TAG}_$N" ] && break; kill_full_up; sleep 10; done
[ -f "$ST/hfx_${TAG}_$N" ] && say "expert_$N は HF にある" || say "★ expert_$N の退避が 10 分で終わらない(zip は作る)"
say "(c) 提出 zip(PACK_ONLY=1: 作る・静的検査・HF)"
PACK_ONLY=1 bash ~/r3x/pi_pack.sh "$RUN/checkpoint" "${TAG}c$N" "$TAG" t2 2>&1 | tail -14
Z=/work/sub_t2_${TAG}c${N}_G.zip
[ -s "$Z" ] || { say "★ zip が無い"; exit 1; }
say "(d) 動的スモーク"
VS=/work/kit/validate_submission.py; [ -f ~/r3x/validate_submission.py ] && VS=~/r3x/validate_submission.py
( cd /work && ~/venv_pi/bin/python "$VS" "$Z" --port 8931 2>&1 | tail -15 | cut -c1-240 )
say "FINISH_R3T2M4_DONE"
