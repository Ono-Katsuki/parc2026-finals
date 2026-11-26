#!/bin/zsh
# ★ 11/21 測定の列 d(列 c の並べ直し。列 c の親 98085 は段 3 = hn15_u951 の途中で止め、段 3 の zf2 はそのまま終わらせる)。
#   並べ直しの理由(r3x 11/21 11:40): 什器の全部重ね 1/24 の原因は「点の読み手の精度」だけ(点だけ ft23k で 5/24・得 4 失 0・摂動なしは 18/24 のまま)。
#     → 直し: (a) 評価と同じ作りの全部重ねで什器の画を撮り(段 1・2)、ft23k から教え直す(学習は Pod)。(b) ft23k を提出の形に入れるための対: 新しい頭 hn15 の什器(段 3)と 2 つ目の種 fx952(段 3〜5)。
#     その後に、摂動 1 種類ずつ(段 6〜8)と、列 c の残り(段 9〜12)。
#   各段が自分で Mac の錠を取る。段どうしは独立なので 1 段が止まっても次へ進み、★ の行を残す。印 Q1121D_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh; FL=$PWD/$F
st() { n=$1; shift; echo "$(date +%H:%M) 段 $n 開始"; "$@" > $F/q1121d_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"; echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/q1121d_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)" }
st 1_fxg7        $S/fxg_run.sh $S/gt_fx_a7 5 100 3 7
st 2_fxg8ho      $S/fxg_run.sh $S/gt_fx_a8ho 4 8 2 8
st 3_hfl23       $S/zf5.sh hfl23 "T3_FLOG=$FL/hfl23_flog" "fx fx951 fx952" work/t3sub_kzh15_fxl23
st 4_fxl_952     $S/zf5.sh fxl   "T3_FLOG=$FL/fxl_flog"   "fx952" work/t3sub_kzs15_fxl
st 5_fxl23_952   $S/zf5.sh fxl23 "T3_FLOG=$FL/fxl23_flog" "fx952" work/t3sub_kzs15_fxl23
st 6_fxl23b      $S/zf4.sh fxl23b "T3_FLOG=$FL/fxl23b_flog" "fx951" work/t3sub_kzs15_fxl23 bg
st 7_fxl23v      $S/zf4.sh fxl23v "T3_FLOG=$FL/fxl23v_flog" "fx951" work/t3sub_kzs15_fxl23 view
st 8_fxl23n      $S/zf4.sh fxl23n "T3_FLOG=$FL/fxl23n_flog" "fx951" work/t3sub_kzs15_fxl23 noise
st 9_kzs15s_gx   $S/zf3.sh kzs15s "" "gx" work/t3sub_kzs15s
st 10_zf03r_c952 $S/zf1.sh zf03r "" "c952"
st 11_hn36       $S/zf2.sh hn36 "" "c951 ccl" work/t3sub_kzs15_hn36
st 12_kzs15s_gx951 $S/zf3.sh kzs15s "" "gx951" work/t3sub_kzs15s
echo Q1121D_DONE
