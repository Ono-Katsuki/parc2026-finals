#!/usr/bin/env zsh
# ★ 11/17 午後(12:16 に Mac が watchdog で再起動: 評価 2 本 + 網の学習を同時に回していた → 以後は直列)。
#   網の学習し直し(cam_net3、単独)→ t3sub_k(= t3sub_i の cam.pt だけ cam_net3)→ 網ありで 素 u40 80(今 27)・素 gtrh 132(今 74)・視点だけ 60(旧網 35・網なし 8)。印 D9I_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; K=work/t3sub_k
until ( set -o noclobber; echo "d9i $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
[ -f $ST/cam_net3.pt ] || PYTHONUNBUFFERED=1 ./venv/bin/python $ST/cam_net3.py $ST/cam_net3.pt 30 > $ST/cam_net3.out 2>&1 < /dev/null
grep -aq CAMNET3_DONE $ST/cam_net3.out && [ -f $ST/cam_net3.pt ] || { echo "網の学習が終わっていない"; exit 1; }
echo "$(date +%H:%M) 網: $(grep -a '周 30' $ST/cam_net3.out | cut -c1-400)"
[ -d $K ] || { cp -R work/t3sub_i $K && rm -rf $K/__pycache__ && ln -sfn $PWD/$ST/cam_net3.pt $K/model_weights/cam.pt; }
[ "$(readlink $K/model_weights/cam.pt)" = "$PWD/$ST/cam_net3.pt" ] || { echo "cam.pt の張り替え失敗"; exit 1; }
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="$6" EXTRA="$5" $ST/e2eqx.sh $1_$k $K work/t3sub/$2_$k $3 2 $(($4+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; }
B="--meta work/t3_train/BENCH.json"
run k_u40 g17_u40 work/t3_u55_init 8851 "$B" ""; run k_gh g17_gh work/t3_gtr_init_h 8853 "$B" ""; run k_v cs work/t3_gtr_init_h 8855 "$B --cond-hard --cond-seed 951" view
echo "$(date +%H:%M) D9I_DONE"
