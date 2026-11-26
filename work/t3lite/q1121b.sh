#!/bin/zsh
# ★ 11/21 測定の列 b(q1121a.sh の並べ直し。a は 1 段目が錠を待っている間に止めた = 何も走らせていない)。
#   足したもの: 什器の全部重ねの切り分け(後回し #4)。記録の口つきの写し work/t3sub_kzs15_fxl(fxl_patch.py。動きは上限 0.15 版 kzs15s と同じ)で
#   什器だけ 12 課題を 摂動なし → 全部重ね → 摂動 1 種類ずつ(背景と照明 bg・カメラ view・画像ノイズ noise。乱数の引きは全部重ねと同じ = 対になる)。
#   各段が自分で Mac の錠(work/t2eval/.mac_busy)を取る。段どうしは独立の測定なので、1 段が止まっても次へ進み、★ の行を残す。印 Q1121B_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh; FL=$PWD/$F
st() { n=$1; shift; echo "$(date +%H:%M) 段 $n 開始"; "$@" > $F/q1121b_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"; echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/q1121b_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)" }
st 1_hn15_c952  $S/zf2.sh hn15 "" "c952" work/t3sub_kzs15_hn
st 2_fxl        $S/zf4.sh fxl  "T3_FLOG=$FL/fxl_flog"  "fx fx951" work/t3sub_kzs15_fxl
st 3_fxlb       $S/zf4.sh fxlb "T3_FLOG=$FL/fxlb_flog" "fx951" work/t3sub_kzs15_fxl bg
st 4_fxlv       $S/zf4.sh fxlv "T3_FLOG=$FL/fxlv_flog" "fx951" work/t3sub_kzs15_fxl view
st 5_fxln       $S/zf4.sh fxln "T3_FLOG=$FL/fxln_flog" "fx951" work/t3sub_kzs15_fxl noise
st 6_hn15_u951  $S/zf2.sh hn15 "" "u951" work/t3sub_kzs15_hn
st 7_kzs15s_gx  $S/zf3.sh kzs15s "" "gx" work/t3sub_kzs15s
st 8_zf03r_c952 $S/zf1.sh zf03r "" "c952"
st 9_hn36       $S/zf2.sh hn36 "" "c951 ccl" work/t3sub_kzs15_hn36
st 10_kzs15s_gx951 $S/zf3.sh kzs15s "" "gx951" work/t3sub_kzs15s
echo Q1121B_DONE
