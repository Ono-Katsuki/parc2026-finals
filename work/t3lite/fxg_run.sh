#!/bin/zsh
# ★ 11/21 データ作り: 什器の点の読み手の教え直し用の画(fx_gen7.py)を、Mac の錠を取って分割で撮る。
#   usage: fxg_run.sh <出力 dir> <分割の数> <環境の数/課題> <配置の数/環境> <種>   印 FXG_DONE
cd ~/dev/PARC2026_pre || exit 1; O=$1; N=$2; S=work/t3lite; L=work/t2eval/.mac_busy; T=${O:t}
until ( set -o noclobber; echo "fxg $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) fxg $O 分割 $N 環境 $3 配置 $4 種 $5"
P=(); for k in $(seq 0 $((N-1))); do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python $S/fx_gen7.py $O $k/$N $3 $4 $5 > $S/fxh/fxg_${T}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) 合計 $(ls $O | grep -c 'npz$') 枚 / 印 $(grep -ah FXGEN7_DONE $S/fxh/fxg_${T}_?.log | tr '\n' ' ') / ★ の行 $(cat $S/fxh/fxg_${T}_?.log | grep -ac '作れない\|reset 失敗\|Traceback\|出どころが無い')"
echo FXG_DONE
