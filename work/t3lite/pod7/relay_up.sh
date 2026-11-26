#!/bin/zsh
# ★ 11/21 Mac の手本の置き場 work/t3lite/<名> を、T2 の Pod(POD_ID)経由で T3 の Pod(POD_ID)の /root/p8/<名> へ送る。
#   usage: relay_up.sh <名 例 gt_fx_a14ho>   Mac → T3 の直通は 40KB/s まで落ちる。Mac → T2・Pod 間は速い。T2 の Pod には一時ファイル 1 つ置いて消すだけ(GPU・学習には触らない)。
#   送った後に npz の枚数を Mac と突き合わせる。T2 の Pod が止まった後は使えない。印 RELAY_UP_DONE
set -uo pipefail; cd ~/dev/PARC2026_pre/work/t3lite || exit 1
N=$1; [ -d $N ] || { echo "★ 置き場が無い $N"; exit 1; }
SC=/tmp/scratchpad; O=$(cat $SC/sshopt); T=$SC/relay_$N.tar
n0=$(ls $N | grep -c 'npz$'); date "+%H:%M:%S 始め $N $n0 枚"
COPYFILE_DISABLE=1 tar cf $T $N || { echo "★ tar 失敗"; exit 1; }
scp ${=O} -q -P 22150 $T root@POD_IP:/root/relay_$N.tar || { echo "★ scp1 失敗"; rm -f $T; exit 1; }
rm -f $T; date "+%H:%M:%S SCP1_DONE"
ssh ${=O} -o ConnectTimeout=15 -A -p 22150 root@POD_IP "scp -q -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/kh_fx8 -P 13674 /root/relay_$N.tar root@POD_IP:/root/p8/$N.tar; r=\$?; rm -f /root/relay_$N.tar; exit \$r" || { echo "★ scp2 失敗"; exit 1; }
n1=$(ssh ${=O} -o ConnectTimeout=15 -p 13674 root@POD_IP "cd /root/p8 && tar xf $N.tar --no-same-owner && rm -f $N.tar && ls $N | grep -c 'npz\$'")
[ "$n0" = "$n1" ] || { echo "★ 枚数が合わない Mac $n0 Pod $n1"; exit 1; }
date "+%H:%M:%S RELAY_UP_DONE $N $n1 枚"
