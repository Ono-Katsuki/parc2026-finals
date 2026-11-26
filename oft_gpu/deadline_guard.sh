#!/bin/bash
# box は起動から 12 時間で必ず止まる(延長ボタンは Hub が「起動時刻 + 12h」に丸めるので効かない、2026-09-30 確認)。
# 止まる前に失うものを減らす見張り(box_chain.sh が 1 インスタンスに 1 本だけ背景で起こす。錠 $ROOT/.deadline_guard.lock):
#   期限の GUARD_MIN 分前: 学習が走っていれば合図 $ROOT/.save_now を置く → 学習(train_oft_sft.py)が勾配累積の切れ目で
#     再開点を書いて合図を消す → ~/data を data-push(再開点・評価の途中結果 evalpart・印・ログ)
#   期限の GUARD_MIN2 分前: もう一度 data-push(その後に付いた印・評価の続きを拾う)
# 期限は OMNICAMPUS_SESSION_DEADLINE_CAP(Hub が付ける ISO 8601)。無ければ何もしない。
set -u
ROOT=${ROOT:-/work}; P=${PARC_P:-$HOME/data/parc}
LOG=$P/deadline_guard.log
say() { echo "$(date '+%m/%d %H:%M:%S') deadline_guard: $*" >> "$LOG"; }
if command -v flock >/dev/null; then exec 8>"$ROOT/.deadline_guard.lock"; flock -n 8 || exit 0; fi   # 既に走っている
dl=${OMNICAMPUS_SESSION_DEADLINE_CAP:-}
[ -n "$dl" ] || { say "期限が分からない(OMNICAMPUS_SESSION_DEADLINE_CAP が無い)→ 何もしない"; exit 0; }
end=$(date -d "$dl" +%s 2>/dev/null) || { say "期限 $dl を読めない → 何もしない"; exit 0; }
g1=$(( end - ${GUARD_MIN:-8} * 60 )); g2=$(( end - ${GUARD_MIN2:-3} * 60 ))
say "期限 $dl($(date -d @"$end" '+%m/%d %H:%M')、pid $$)。$(date -d @"$g1" '+%H:%M:%S') に再開点の合図と push、$(date -d @"$g2" '+%H:%M:%S') にもう一度 push"
push() {  # push <錠を待つ秒>: resume_push.sh・box_chain の persist と同じ錠で直列
  if command -v flock >/dev/null; then
    ( flock -w "$1" 9 || { say "★ 錠が ${1} 秒で取れず push を飛ばした"; exit 0; }
      t0=$(date +%s); parc-home-sync data-push >> "$LOG" 2>&1 && say "data-push した($(( $(date +%s) - t0 )) 秒)" || say "★ data-push 失敗" ) 9>"$ROOT/.push.lock"
  else parc-home-sync data-push >> "$LOG" 2>&1 && say "data-push した"; fi
}
now=$(date +%s); [ "$g1" -gt "$now" ] && sleep $(( g1 - now ))
# ★ 10/01 π のフルパラ(work/train_sft_pi05_fast.py --resume-dir)も同じ合図で再開点を書く
if pgrep -f "oft/train_oft_sft.py|work/train_sft_pi05_fast.py" >/dev/null; then
  touch "$ROOT/.save_now"; say "学習に再開点の合図を置いた"
  for _ in $(seq 1 36); do [ -e "$ROOT/.save_now" ] || break; sleep 5; done
  if [ -e "$ROOT/.save_now" ]; then
    rm -f "$ROOT/.save_now"; say "★ 3 分待っても学習が合図を拾わない(データ読み込み中か古い学習コード)→ 合図を消して push だけ"
  else
    say "学習が再開点を書いた: $(grep -h '止まる前の保存' "$P"/train_*_s*.log "$P"/pi_train_*.log 2>/dev/null | tail -1)"
  fi
else
  say "学習は走っていない → push だけ"
fi
push 240
now=$(date +%s); [ "$g2" -gt "$now" ] && sleep $(( g2 - now ))
push 100
say "終わり(期限まで $(( end - $(date +%s) )) 秒)"
