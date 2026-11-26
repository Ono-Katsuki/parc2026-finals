#!/bin/zsh
# LIBERO-90 の人手デモ 90 本(HF yifengzhu-hf/LIBERO-datasets、計 66.7GB、最大 1.39GB)を
# 1 本ずつ「取得 → 行動と初期状態だけ抜き出す → 元の hdf5 を削除」する(2026-09-29)。
# ★ Mac の空き(約 57GB)に全量は置けないので流し込み。ピーク ≈ 最大ファイル 1.4GB。変換後は 1 タスク 1MB 未満。
# ★ 削除するのは公開データの取得物だけ(再取得可)。1 本ごとに ~/deletion_ledger.txt に 1 行残す。
#   使い方: nohup zsh work/l90_fetch_convert.sh >> work/logs/l90_fetch_convert.log 2>&1 &
set -u
cd ~/dev/PARC2026_pre
TMP=~/dev/libero_demos/l90_stream; OUT=work/pool_human_l90; LIST=work/evalcfg/libero90_hdf5.txt
MIN_FREE_GB=${MIN_FREE_GB:-15}
mkdir -p $TMP $OUT
say() { echo "$(date '+%m/%d %H:%M') $*"; }
while read -r f; do
  [ -z "$f" ] && continue
  n=${f:t}; tid=${n%_demo.hdf5}
  [ -f "$OUT/${tid[1,100]}.npz" ] && { say "済み $tid"; continue; }
  free=$(df -g ~ | tail -1 | awk '{print $4}')
  [ "$free" -ge "$MIN_FREE_GB" ] || { say "★ 空き ${free}GB < ${MIN_FREE_GB}GB。止める"; exit 1; }
  say "取得 $n"
  curl -fsSL -C - --retry 3 --retry-delay 5 -o "$TMP/$n" \
    "https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/$f" || { say "★ 取得失敗 $n(部分ファイルは残す)"; continue; }
  ./venv/bin/python work/hdf5_to_pool.py --src $TMP --suite libero_90x --out $OUT --per-task 50 | tail -1
  if [ -f "$OUT/${tid[1,100]}.npz" ]; then
    rm -f "$TMP/$n"
    echo "$(date '+%F %T') 削除 $TMP/$n(公開 LIBERO-90 人手デモ。行動と初期状態は $OUT に変換済み、再取得可)" >> ~/deletion_ledger.txt
  else
    say "★ 変換できなかったので $n は残す"
  fi
done < $LIST
say "L90_FETCH_DONE $(ls $OUT/*.npz 2>/dev/null | wc -l | tr -d ' ') タスク"
