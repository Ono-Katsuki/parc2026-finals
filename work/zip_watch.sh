#!/bin/zsh
# レグ完了を見張って提出 zip を ~/Downloads に作る(2026-09-11)。run_pi_legs.sh は編集せず、chain_legs.log の「レグ k 完了」を拾う。
#   Downloads には最新 2 本だけ残す(古い zip は削除して台帳に 1 行。checkpoint が残る限り再生成できる)。
#   使い方: nohup zsh work/zip_watch.sh > work/zip_watch.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
done_tags=""
while true; do
  for k in $(grep -aoE "レグ [0-9]+ 完了" work/chain_legs.log 2>/dev/null | awk '{print $2}' | sort -un); do
    tag=bal_leg$k
    echo "$done_tags" | grep -q " $tag " && continue
    [ -d work/sft_t3_$tag/checkpoint ] || { done_tags="$done_tags $tag "; continue; }
    # レグ実行器が次レグの学習に入ってから焼く(評価中はサーバと sim が CPU を使う)
    sleep 60
    say "zip: $tag"
    zsh work/make_t3pi_zip.sh "$tag" 2>&1 | tail -3
    done_tags="$done_tags $tag "
    # 古い zip を整理(最新 2 本を残す)
    for old in $(ls -t ~/Downloads/sub_t3pi_*.zip 2>/dev/null | tail -n +3); do
      rm -f "$old" "$old.sha256"; echo "$(date '+%Y-%m-%d %H:%M') rm $old (提出 zip の旧レグ。checkpoint から make_t3pi_zip.sh で再生成可)" >> ~/deletion_ledger.txt; say "  古い zip を削除 $old"
    done
  done
  grep -q "PI_LEGS_DONE\|PI_LEGS_STOP" work/chain_legs.log 2>/dev/null && { say "ZIP_WATCH_DONE"; break; }
  sleep 300
done
