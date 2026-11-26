#!/bin/zsh
# ★ 11/20 11:15 採点と同じ描画(Linux・NVIDIA EGL)で T3 の小さな方策を通すための持ち込み。LIBERO-plus(new_objects 6.2GB は除く)を Pod の /root/sim へ。印 UP_DONE
O=$(cat "/tmp/scratchpad/sshopt")
cd $HOME/dev || exit 1
tar cf - --exclude 'LIBERO-plus/libero/libero/assets/new_objects' --exclude '.git' --exclude '__pycache__' --exclude 'LIBERO-plus/static' --exclude 'LIBERO-plus/notebooks' LIBERO-plus | ssh ${=O} -p 38422 root@POD_IP 'mkdir -p /root/sim && cd /root/sim && tar xf - && du -sh LIBERO-plus && echo UP_DONE'
