#!/bin/zsh
# ★ 11/21 測定の列 c(列 b の並べ直し)。
#   経緯: 列 b の 1 段目(hn15 c952 の zf2 94599)は「錠を待っているだけ」と思って pid で止めたが、直前に錠を取って 2 分割を起動していた(前の列が見積もりより 25 分早く終わっていた)。
#         子の e2eqx(96172・96173)は生きていて測定は正しく進む → 段 0 でその終わりを待ち、zf2 がやるはずだった滑らかさの集計をして、残った錠(zf2 94599)を外す。
#   並べ直しの理由: 提出の形(kz 系)の什器の点は古い読み手 qwen_fx(ft17k)。11/19 に視点・見た目・ノイズつきの例で教え直した ft23k は kz 系に入っていない
#         → 記録の口つきの写しを 2 つ(fxl = 提出の形のまま / fxl23 = 点だけ ft23k)用意し、什器 12 課題を 摂動なし・全部重ね で先に測る。評価側は本当の点とカメラ行列を fxh/fxgt/ に残す(旗 fxh/FXGT_ON)。
#   各段が自分で Mac の錠を取る。段どうしは独立の測定なので 1 段が止まっても次へ進み、★ の行を残す。印 Q1121C_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; F=$S/fxh; FL=$PWD/$F; L=work/t2eval/.mac_busy
st() { n=$1; shift; echo "$(date +%H:%M) 段 $n 開始"; "$@" > $F/q1121c_$n.out 2>&1 < /dev/null || echo "★ 段 $n rc=$?"; echo "$(date +%H:%M) 段 $n 終わり: $(grep -a '合計' $F/q1121c_$n.out | tail -4 | tr '\n' ' ' | LC_ALL=C cut -c1-300)" }
echo "$(date +%H:%M) 段 0: hn15_c952 の 2 分割(e2eqx 96172・96173)の終わりを待つ"
while kill -0 96172 2>/dev/null || kill -0 96173 2>/dev/null; do sleep 20; done
echo "$(date +%H:%M) hn15_c952: $(grep -ah '合計' $F/hn15_c952_?.out | tr '\n' ' ')"
./venv/bin/python $S/smq_metrics.py $F/hn15_c952_tj > $F/hn15_c952_smq.txt 2>&1; tail -2 $F/hn15_c952_smq.txt | cut -c1-400
if [ "$(cat $L 2>/dev/null)" = "zf2 94599" ]; then rm -f $L; echo "残っていた錠(zf2 94599)を外した"; else echo "★ 錠が想定と違う: $(cat $L 2>/dev/null)"; fi
sleep 20
st 1_fxl        $S/zf4.sh fxl   "T3_FLOG=$FL/fxl_flog"   "fx fx951" work/t3sub_kzs15_fxl
st 2_fxl23      $S/zf4.sh fxl23 "T3_FLOG=$FL/fxl23_flog" "fx fx951" work/t3sub_kzs15_fxl23
st 3_hn15_u951  $S/zf2.sh hn15 "" "u951" work/t3sub_kzs15_hn
st 4_fxl23b     $S/zf4.sh fxl23b "T3_FLOG=$FL/fxl23b_flog" "fx951" work/t3sub_kzs15_fxl23 bg
st 5_fxl23v     $S/zf4.sh fxl23v "T3_FLOG=$FL/fxl23v_flog" "fx951" work/t3sub_kzs15_fxl23 view
st 6_fxl23n     $S/zf4.sh fxl23n "T3_FLOG=$FL/fxl23n_flog" "fx951" work/t3sub_kzs15_fxl23 noise
st 7_kzs15s_gx  $S/zf3.sh kzs15s "" "gx" work/t3sub_kzs15s
st 8_zf03r_c952 $S/zf1.sh zf03r "" "c952"
st 9_hn36       $S/zf2.sh hn36 "" "c951 ccl" work/t3sub_kzs15_hn36
st 10_kzs15s_gx951 $S/zf3.sh kzs15s "" "gx951" work/t3sub_kzs15s
echo Q1121C_DONE
