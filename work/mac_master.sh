#!/bin/zsh
# 次ラウンドまでの Mac 常時運転(2026-09-12、ユーザーの指示)。RAM 24GB のため直列。
#   1) 一般の人手再生(libero_10)の完了待ち → 2) 構造的家族の全変種再生 → 3) 既存教師プールの最高速追従 → 4) OFT/π 交互収集(切替時に短縮版)
#   nohup zsh work/mac_master.sh > work/logs/mac_master.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/mac_master.pid
# ★ 09/24: 段 1〜3 は完了済み(出力は HF HF_DATA_USER に複製、ローカルの pool_fast_* は削除済み)。再起動時は段 4 へ直行する。
#   stamp を消すと段 1〜3 をやり直す(pool_fast_struct 1,070 本の再生に数時間)。段 3(servo)は学習から外したので実行しない。
if [ -f work/mac_master.stage4.done ]; then
  say "段 1〜3 は完了済み(stamp) → 4) OFT/π 交互収集(alt3)へ直行"; exec zsh work/mac_collect_alt3.sh >> work/logs/mac_collect_alt3.log 2>&1
fi
say "1) 一般再生の完了待ち"; while pgrep -f "run_replay_fast_al[l]" > /dev/null; do sleep 120; done
say "1) 完了: pool_fast_t12 $(ls work/pool_fast_t12/*.npz | wc -l | tr -d ' ') ファイル"
say "2) 構造的家族の全変種再生"; VAR=0 zsh work/run_replay_struct.sh >> work/logs/replay_struct.log 2>&1
say "2) 完了: pool_fast_struct $(ls work/pool_fast_struct/*.npz | wc -l | tr -d ' ') ファイル"
say "3) 既存教師プールの最高速追従"; zsh work/run_servo_teacher_all.sh >> work/logs/servo_teacher_all.log 2>&1
say "3) 完了: $(tail -1 work/logs/servo_teacher_all.log)"
touch work/mac_master.stage4.done
say "4) OFT/π 交互収集を開始"; exec zsh work/mac_collect_alt3.sh >> work/logs/mac_collect_alt3.log 2>&1
