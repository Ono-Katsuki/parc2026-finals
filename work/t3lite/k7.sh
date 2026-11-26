#!/bin/zsh
# ★ 11/19 21:20 kind7: kind6(gt_view3 入り)に、gt_view3 のノイズつき写し(gt_view3_nz、gt_nz.py 2 本おき)を足して学習し直す。
#   根拠: kind6 は通しで 視点 42→48・ぼけ 43→49・全重ね 29→32(上限は視点 51)。居間・書斎のぼけ入りの絵は学習に無かった。
#   通しは kind6 と同じ 4 条件(相手 s6k_*: 視点 48・ぼけ 49・全重ね 32・摂動なし 54)。測定用の写し work/t3sub_s6k7。印 K7_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; PY=./venv/bin/python
until ( set -o noclobber; echo "k7 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
if [ ! -d $S/gt_view3_nz ]; then PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus $PY $S/gt_nz.py $S/gt_view3_nz $S/gt_view3 2 > $S/gt_view3_nz.log 2>&1 < /dev/null; grep -q GTNZ_DONE $S/gt_view3_nz.log || { echo "★ 写し失敗"; exit 1; }; fi
echo "$(date +%H:%M) gt_view3_nz $(ls $S/gt_view3_nz | wc -l)"
KN_EXTRA=gt_view3,gt_view3_nz $PY $S/kind_net.py --ref work/t3sub_k/model_weights/yaw.pt --per 3000 --epochs 120 --noise .08 --out $S/kindd/kind7.pt > $S/kindd/kind7.out 2>&1 < /dev/null; grep -q KIND_NET_DONE $S/kindd/kind7.out || { echo "★ 学習失敗"; exit 1; }
echo "$(date +%H:%M) kind7: $(grep -a 'gt_view_ho' $S/kindd/kind7.out | tail -1 | cut -c1-160)"
D=work/t3sub_s6k7; mkdir -p $D/model_weights; cp work/t3sub_s6k/policy_server.py work/t3sub_s6k/requirements.txt $D/
for f in work/t3sub_s6k/model_weights/*; do n=${f:t}; [ $n = kind.pt ] && continue; [ -e $D/model_weights/$n ] || ln -s "$(readlink $f)" $D/model_weights/$n; done; [ -e $D/model_weights/kind.pt ] || ln -s $PWD/$S/kindd/kind7.pt $D/model_weights/kind.pt
n=0; for m in "" view noise none; do t=${m:-all}; P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0 T3_GLOG=$PWD/$S/fxh/s6k7_${t}_$k.glog" VIS_ONLY="$m" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6k7_${t}_$k $D work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9051+n+k)) > $S/fxh/s6k7_${t}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6k7_$t: $(grep -ah '合計' $S/fxh/s6k7_${t}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo K7_DONE
