#!/bin/zsh
# 11/14 提出の形 work/t3sub_g を什器 9 課題の学習外 ep(200〜209)で測る。出力 work/t3lite/fxho.out、終わりの印 FXHO_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "fxho $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 SUB=work/t3sub_g EPS=10 LO=200 SHARD=$k/2 caffeinate -i ./venv/bin/python work/t3lite/fx_srv.py $(cat work/t3lite/fx9.txt) > work/t3lite/fxh/fxho_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
grep -ah "FXSRV_DONE\|成功\|合計" work/t3lite/fxh/fxho_?.log | tail -24 | cut -c1-200
echo "$(date +%H:%M) FXHO_DONE"
