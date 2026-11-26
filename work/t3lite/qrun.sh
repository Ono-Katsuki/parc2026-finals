#!/bin/zsh
# ★ 11/21 測定の列の回し手(列 e の後継)。段の一覧を台本でなく表 work/t3lite/fxh/qf.list から毎回読み直す = 走っている間に行を足したり、先頭へ割り込ませたりできる(台本は書き換えない)。
#   表の 1 行 = <段の名前><TAB><コマンド>。# で始まる行と空行は飛ばす。上から見て、名前がまだ work/t3lite/fxh/qf.done に無い最初の行を回す(始める時に名前を done に書く = やり直しはしない)。
#   各段が自分で Mac の錠を取る(zf1〜zf5・fxg_run)。段どうしは独立なので 1 段が止まっても次へ進み、★ の行を残す。表を回し切ったら終わる(印 QRUN_DONE。行を足したらもう一度起動する)。
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh; Q=$F/qf.list; D=$F/qf.done; touch $D
while true; do
  line=""
  while IFS= read -r l; do
    [ -z "$l" ] && continue; [[ "$l" = \#* ]] && continue
    n=${l%%$'\t'*}; grep -qxF -- "$n" $D || { line=$l; break; }
  done < $Q
  [ -z "$line" ] && break
  n=${line%%$'\t'*}; c=${line#*$'\t'}
  echo "$n" >> $D; echo "$(date +%H:%M) 段 $n 開始"
  eval "$c" > $F/qf_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"
  echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/qf_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)"
done
echo QRUN_DONE
