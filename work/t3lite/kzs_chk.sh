#!/bin/zsh
# ★ 11/20 提出の形に組み立てた置き場(work/t3sub_<名>s。mk_t3kz.sh)を 環境変数なし で起こし、公式 4 課題 × init 10 を回す(起動・重みの読み込み・壊れていないかの確認。
#   摂動なしは種を固定しないので本ごとの一致は見ない。相手は s6dz_off 39/40)。usage: kzs_chk.sh <kzp|kza|kzn|kzan>  印 KZS_CHK_DONE
cd ~/dev/PARC2026_pre || exit 1; V=$1; S=work/t3lite; L=work/t2eval/.mac_busy; F=$HOME/dev/PARC2026_final/compe/t3/assets; D=work/t3sub_${V}s
[ -d $D/model_weights ] || { echo "★ 置き場が無い $D"; exit 1; }
until ( set -o noclobber; echo "kzs_chk $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="" $S/e2eqx.sh ${V}s_off_$k $D work/t3sub/offb_$k $F/init_files/libero_t3 10 $((9181+k)) > $S/fxh/${V}s_off_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) ${V}s_off: $(grep -ah '合計' $S/fxh/${V}s_off_?.out | tr '\n' ' ')"; grep -ah "^[A-Za-z_0-9]* *n [0-9]" $S/fxh/${V}s_off_?.out | cut -c1-110
grep -ac "Traceback\|Error" $S/fxh/${V}s_off_0.srv $S/fxh/${V}s_off_1.srv
echo KZS_CHK_DONE
