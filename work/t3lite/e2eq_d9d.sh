#!/bin/zsh
# ★ 11/17 素の −6(ft20v + dref9v で 54/60)の切り分け: 今の Qwen + dref9v(補正器だけ替えた形、網なし)を素で。f20_r(Qwen だけ替えた形)56 と並べる。印 D9D_DONE
cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; G=$PWD/work/t3sub_g; J=work/t3sub_j
while ps -axo command | grep -q "[e]2eq_d9[bc].sh"; do sleep 30; done
until ( set -o noclobber; echo "d9d $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
rm -rf $J; mkdir -p $J/model_weights; cp $G/policy_server.py $G/requirements.txt $J/; for f in $G/model_weights/*; do ln -s $f $J/model_weights/$(basename $f); done
rm $J/model_weights/sense.pt; ln -s $PWD/$ST/refd/dref9v.pt $J/model_weights/sense.pt
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="" $ST/e2eqx.sh d9_g_$k $J work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8843+k)) > $ST/fxh/d9_g_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) d9_g: $(grep -ah '合計' $ST/fxh/d9_g_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) D9D_DONE"
