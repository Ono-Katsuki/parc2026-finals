#!/bin/zsh
# Mac → T2 の Pod(速い)→ 新しい Pod(Pod 間は速い)。Mac → 新しい Pod の直通が 40KB/s まで落ちたための中継。T2 の Pod には一時ファイル 1 つ置いて消すだけ(GPU には触らない)
SC=/tmp/scratchpad; O=$(cat $SC/sshopt)
date "+%H:%M:%S 始め"
scp ${=O} -P 22150 $SC/a9.tar root@POD_IP:/root/relay_a9.tar || { echo "★ scp1 失敗"; exit 1; }
date "+%H:%M:%S SCP1_DONE"
ssh ${=O} -A -p 22150 root@POD_IP 'scp -q -o UserKnownHostsFile=/tmp/kh_fx8 -P 13674 /root/relay_a9.tar root@POD_IP:/root/p8/a9.tar && ls -l /root/relay_a9.tar | awk "{print \$5}" && rm -f /root/relay_a9.tar && echo SCP2_DONE' || { echo "★ scp2 失敗"; exit 1; }
ssh ${=O} -p 13674 root@POD_IP 'cd /root/p8 && ls -l a9.tar | awk "{print \$5}" && tar xf a9.tar --no-same-owner && echo "gt_fx_a9 $(ls gt_fx_a9 | grep -c npz)" && rm -f a9.tar && echo UNTAR_DONE'
date "+%H:%M:%S RELAY_DONE"
