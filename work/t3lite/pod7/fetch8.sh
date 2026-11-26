#!/bin/zsh
# ★ 11/21 什器の点の読み手の教え直し(Pod POD_ID・/root/p8/out)の LoRA を Mac の work/t3lite/pod7/w8/<名> へ持ち帰る。
#   usage: fetch8.sh <名(ft24a で始まる)> [relay|direct]   既定 relay = T2 の Pod(POD_ID)経由(Mac ↔ 新しい Pod の直通は 200KB/s、Pod 間と Mac ↔ T2 は速い)。
#   T2 の Pod には /root/relay_ck に一時置きして消すだけ(GPU・学習には触らない)。T2 の Pod が止まった後は direct。持ち帰ったら Pod 側と sha256 を突き合わせる。印 FETCH8_DONE
set -uo pipefail; cd ~/dev/PARC2026_pre || exit 1
N=$1; M=${2:-relay}; D=work/t3lite/pod7/w8; [[ $N = ft24[ab]* ]] || { echo "★ 名前が ft24a・ft24b で始まらない"; exit 1; }
mkdir -p $D; [ -e $D/$N ] && { echo "★ もうある $D/$N"; exit 1; }
SC=/tmp/scratchpad; O=$(cat $SC/sshopt)
date "+%H:%M:%S 始め $N $M"
if [ $M = relay ]; then
  ssh ${=O} -o ConnectTimeout=15 -A -p 22150 root@POD_IP "rm -rf /root/relay_ck && mkdir -p /root/relay_ck && scp -q -r -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/kh_fx8 -P 13674 root@POD_IP:/root/p8/out/$N /root/relay_ck/ && du -sk /root/relay_ck/$N" || { echo "★ Pod 間の写し失敗"; exit 1; }
  scp ${=O} -q -r -P 22150 root@POD_IP:/root/relay_ck/$N $D/ || { echo "★ T2 → Mac 失敗"; exit 1; }
  ssh ${=O} -o ConnectTimeout=15 -p 22150 root@POD_IP 'rm -rf /root/relay_ck; ls -d /root/relay_ck 2>/dev/null | wc -l'
else
  scp ${=O} -q -r -P 13674 root@POD_IP:/root/p8/out/$N $D/ || { echo "★ 直通失敗"; exit 1; }
fi
a=$(ssh ${=O} -o ConnectTimeout=15 -p 13674 root@POD_IP "sha256sum /root/p8/out/$N/adapter_model.safetensors" | cut -c1-64); b=$(shasum -a 256 $D/$N/adapter_model.safetensors | cut -c1-64)
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "★ sha が合わない Pod $a Mac $b"; exit 1; }
ls -l $D/$N | awk '{print $5, $9}'; date "+%H:%M:%S FETCH8_DONE $N sha ${b:0:16}"
