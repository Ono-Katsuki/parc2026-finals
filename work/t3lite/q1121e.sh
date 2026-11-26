#!/bin/zsh
# ★ 11/21 測定の列 e(列 d の並べ直し。列 d の親は段 1 = gt_fx_a7 の生成の途中で止め、段 1 の fxg_run はそのまま終わらせる)。
#   並べ直しの理由(12:00): 新しい頭 hn15 は学習外 u951 で 27 → 25(得 1 失 3)→ 11/22 の枠は kzs15 の側。hn15 の什器(hfl23)は急がない → 後ろへ。
#     什器の点の読み手の教え直しは、全部重ねの画の種類(背景・照明・視点・ノイズの引き)が効く → 2 つ目の生成(種 9・100 環境 × 3)を先に足す。
#   各段が自分で Mac の錠を取る。段どうしは独立なので 1 段が止まっても次へ進み、★ の行を残す。印 Q1121E_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh; FL=$PWD/$F
st() { n=$1; shift; echo "$(date +%H:%M) 段 $n 開始"; "$@" > $F/q1121e_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"; echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/q1121e_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)" }
st 1_fxg8ho      $S/fxg_run.sh $S/gt_fx_a8ho 4 8 2 8
st 2_fxg9        $S/fxg_run.sh $S/gt_fx_a9 4 100 3 9
st 3_fxl_952     $S/zf5.sh fxl   "T3_FLOG=$FL/fxl_flog"   "fx952" work/t3sub_kzs15_fxl
st 4_fxl23_952   $S/zf5.sh fxl23 "T3_FLOG=$FL/fxl23_flog" "fx952" work/t3sub_kzs15_fxl23
st 5_fxl23n      $S/zf4.sh fxl23n "T3_FLOG=$FL/fxl23n_flog" "fx951" work/t3sub_kzs15_fxl23 noise
st 6_fxl23v      $S/zf4.sh fxl23v "T3_FLOG=$FL/fxl23v_flog" "fx951" work/t3sub_kzs15_fxl23 view
st 7_fxl23b      $S/zf4.sh fxl23b "T3_FLOG=$FL/fxl23b_flog" "fx951" work/t3sub_kzs15_fxl23 bg
st 8_hfl23       $S/zf5.sh hfl23 "T3_FLOG=$FL/hfl23_flog" "fx fx951 fx952" work/t3sub_kzh15_fxl23
st 9_kzs15s_gx   $S/zf3.sh kzs15s "" "gx" work/t3sub_kzs15s
st 10_zf03r_c952 $S/zf1.sh zf03r "" "c952"
st 11_hn36       $S/zf2.sh hn36 "" "c951 ccl" work/t3sub_kzs15_hn36
st 12_kzs15s_gx951 $S/zf3.sh kzs15s "" "gx951" work/t3sub_kzs15s
echo Q1121E_DONE
