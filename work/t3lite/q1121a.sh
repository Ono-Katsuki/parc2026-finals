#!/bin/zsh
# ★ 11/21 測定の列(順番を固定): 新しい頭 hn15 の採否の残り + 網羅の地図(今の提出の型 kz で測ったことの無い組 = 什器だけ fx・物差しに入っていない学習済み 36 課題 gx)。
#   各段が自分で Mac の錠(work/t2eval/.mac_busy)を取る。段どうしは独立の測定なので、1 段が止まっても次へ進み、★ の行を残す。印 Q1121A_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh
st() { n=$1; shift; echo "$(date +%H:%M) 段 $n 開始"; "$@" > $F/q1121a_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"; echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/q1121a_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)" }
st 1_hn15_c952  $S/zf2.sh hn15 "" "c952" work/t3sub_kzs15_hn
st 2_kzs15s_fx  $S/zf3.sh kzs15s "" "fx fx951" work/t3sub_kzs15s
st 3_hn15_u951  $S/zf2.sh hn15 "" "u951" work/t3sub_kzs15_hn
st 4_kzs15s_gx  $S/zf3.sh kzs15s "" "gx" work/t3sub_kzs15s
st 5_zf03r_c952 $S/zf1.sh zf03r "" "c952"
st 6_hn36       $S/zf2.sh hn36 "" "c951 ccl" work/t3sub_kzs15_hn36
st 7_kzs15s_gx951 $S/zf3.sh kzs15s "" "gx951" work/t3sub_kzs15s
echo Q1121A_DONE
