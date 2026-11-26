#!/usr/bin/env zsh
# ★ 11/17 夜 (1) ノイズ増強つきの視点の網 cam_net4 を t3sub_m に入れて 全重ね・ノイズ・素 u40・素 gtrh・視点(相手 k: 17/46/24/77/35)
#            (2) 名前の分岐(掴む点のずれ GOFS・フライパンの型 FRY)を切った版を t3sub_k で素 u40・gtrh(置き換えの合格線)。直列・印 D9K_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; M=work/t3sub_m
while ps -axo command | grep -q "[c]am_net4.sh"; do sleep 30; done
grep -q CAMNET4_DONE $ST/cam_net4.out || { echo "cam_net4 が終わっていない"; exit 1; }
until ( set -o noclobber; echo "d9k $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) 網: $(grep -a '周 30' $ST/cam_net4.out | cut -c1-500)"
[ -d $M ] || { cp -R work/t3sub_k $M && rm -rf $M/__pycache__ && ln -sfn $PWD/$ST/cam_net4.pt $M/model_weights/cam.pt; }
[ "$(readlink $M/model_weights/cam.pt)" = "$PWD/$ST/cam_net4.pt" ] || { echo "cam.pt の張り替え失敗"; exit 1; }
run() { P=(); for k in 0 1; do XENV="$7" VIS_ONLY="$6" EXTRA="$5" $ST/e2eqx.sh $1_$k $8 work/t3sub/$2_$k $3 2 $(($4+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 951"; H=work/t3_gtr_init_h; N="T3_CAMNET=1"
run m_3 cs $H 8871 "$C" "" $N $M; run m_n cs $H 8873 "$C" noise $N $M; run m_u40 g17_u40 work/t3_u55_init 8875 "$B" "" $N $M; run m_gh g17_gh $H 8877 "$B" "" $N $M; run m_v cs $H 8879 "$C" view $N $M
run kx_u40 g17_u40 work/t3_u55_init 8881 "$B" "" "T3_CAMNET=1 T3_GOFS=0 T3_FRY=0" work/t3sub_k; run kx_gh g17_gh $H 8883 "$B" "" "T3_CAMNET=1 T3_GOFS=0 T3_FRY=0" work/t3sub_k
echo "$(date +%H:%M) D9K_DONE"
