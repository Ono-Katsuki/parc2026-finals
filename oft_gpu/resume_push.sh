#!/bin/bash
# 学習中の再開点を ~/data の永続側(S3)へ送る(2026-09-30、点検で発覚)。
#   train_oft_sft.py が PARC_RESUME_HOOK=このファイル で再開点を書いた直後に背景で起動する: resume_push.sh <再開点dir> <step>
#   ~/data は parc-home-sync data-push した分しか新しいインスタンスに戻らない。学習レーンは レッグが終わるまで push しないので、
#   枠切れ・インスタンスの入れ替えで再開点が消え、同じレッグが step 0 からやり直しになっていた。
#   box_chain の persist と同じ錠で直列にする(同時に 2 本の push を走らせない。待ってから押す)。
command -v parc-home-sync >/dev/null || exit 0
lock=${ROOT:-/work}/.push.lock
# ★ 09/30(点検 4 回目): このプロセスは学習の標準出力(セルへのパイプ)を受け継ぐ。持ったまま錠を待つと、先の push(最初の 70GB など)が
#   長引く・固まる間はパイプが閉じず、レッグの終わりで学習レーンが無出力のまま止まっていた(偽の box で再現。1h 無出力で box が止まる)。
#   1 行だけセルに出して、以後は ~/data の log へ。錠は 30 分で諦める(次の再開点で押す)
echo "resume_push: step ${2:-?} の再開点を data-push へ($(date '+%H:%M')、結果は ${PARC_P:-$HOME/data/parc}/resume_push.log)"
exec >>"${PARC_P:-$HOME/data/parc}/resume_push.log" 2>&1 </dev/null
push() { parc-home-sync data-push && echo "$(date '+%m/%d %H:%M') resume_push: step ${2:-?} の再開点を data-push した"; }
if command -v flock >/dev/null; then
  ( flock -w 1800 9 || { echo "$(date '+%m/%d %H:%M') resume_push: step ${2:-?} は錠を 30 分待っても取れず見送り(次の再開点で押す)"; exit 0; }
    push "$@" ) 9>"$lock"
else
  push "$@"
fi
exit 0
