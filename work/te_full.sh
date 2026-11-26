#!/bin/zsh
# te_full.sh <名前> <環境変数...> : 80 課題(T1 20+20・T2 20+20)を 1 設定で。出力 eval_te_{名前}{,b,t2,t2b}
source <(sed -n '1,16p' $HOME/dev/PARC2026_pre/work/te_cfg/te_ab2.sh | grep -v '^#!')
n=$1; shift
TF=$HOME/dev/PARC2026_pre/work/te_cfg/te_tasks.txt run ${n} "$@"
TF=$HOME/dev/PARC2026_pre/work/te_cfg/te_tasks_b.txt run ${n}_b "$@"
TF=$HOME/dev/PARC2026_pre/work/te_cfg/te_tasks_t2.txt run ${n}_t2 "$@"
TF=$HOME/dev/PARC2026_pre/work/te_cfg/te_tasks_t2b.txt run ${n}_t2b "$@"
