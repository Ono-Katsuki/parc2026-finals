#!/bin/zsh
# ディスクの番(11/23 夜): 学習 ft7(pid は引数)が生きている間、空きが 3GB を切ったら学習を止める(ディスク枯渇で黙って壊れるのを防ぐ)。5 分ごとに空きと swap を 1 行
while kill -0 $1 2>/dev/null; do f=$(df -g / | tail -1 | awk '{print $4}'); echo "$(date +%H:%M) 空き ${f}GB $(sysctl -n vm.swapusage | cut -c1-48)"; [ $f -lt 3 ] && { echo "★ 空き 3GB 未満 → 学習を止める"; kill $1; exit 1; }; /bin/sleep 300; done; echo DGUARD_END
