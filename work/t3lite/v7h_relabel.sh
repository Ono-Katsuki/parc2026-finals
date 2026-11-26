#!/bin/zsh
# ★ 11/21 置く側の旗(v7np = NTOP=.035 PLACE_SERVO=1 OVP=.02。先生だけの対 150 本で 得 3 失 0・step −4.2%)で、頭の学習に使った束のラベルを付け直す(relabel2.py・シムなし・1 本)。
#   束は head_f3 の学習(fxtrain.py --old)と同じ並び: 掴んで置く型 9 束 + 本の束 8 つ。環境変数は cadhd2.sh と同じ。出力 work/t3lite/v7h/<束の名前>/  印 V7H_RELABEL_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; D=$S/mini27; D0=$S/mini25
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1 HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
SRC=$D/old_rl,$D/old_rlu,$D0/rlp,$D/old_rl2,$D/old_rlu2,$D/old_r1,$D/old_u1,$D/old_r2,$D/old_u2,$D/c1,$D/o1,$D/s1,$D/d1,$D/c2,$D/o2,$D/s2,$D/d2
echo "$(date +%H:%M) 付け直し開始"
nice -n 10 ./venv/bin/python $S/relabel2.py --data $SRC --out $S/v7h --flags NTOP=.035,PLACE_SERVO=1,OVP=.02 || { echo "★ relabel2 が失敗"; exit 1; }
bad=0; for d in ${(s:,:)SRC}; do a=$(ls $d | grep -c '\.npz$'); b=$(ls $S/v7h/${d:t} | grep -c '\.npz$'); [ "$a" = "$b" ] || { echo "★ 本数が合わない ${d:t}: 元 $a 出力 $b"; bad=1; }; done
[ $bad = 0 ] || exit 1
echo "$(date +%H:%M) V7H_RELABEL_DONE"
