#!/bin/bash
# ★ 10/30 r3x の 4 段目(r3x_stage3.sh を固定ノイズの待ちの間に止めて差し替え)。記録 records/2026-10-30/r3x.md。
#   setsid nohup bash ~/r3x/r3x_stage4.sh >> ~/r3x/boot.log 2>&1 < /dev/null &
# 1) 初期ノイズ固定 memG(r3mem・π ベース)・memH(r3mem)を待つ → 比較 → 止める
# 2) seed 44・45(memV・memW)を r3mem・π ベースで → 比較 → 止める(seed 42〜45 の 4 本で上積みを見る)
# 3) push → T2 の残りを平均化 OFT で → R3X_BOOT_DONE(見張りの合図)
P=$HOME/data/parc; ST=$P/stamps; PY=/home/katsuki-ono/venv_parc/bin/python
wait_stamps() {  # wait_stamps <最大秒> <印...>
  local lim=$1 t0; shift; t0=$(date +%s)
  while :; do
    local k=0 s; for s in "$@"; do [ -f "$ST/$s" ] && k=$((k + 1)); done
    [ $k -eq $# ] && { echo "印 $k/$# 済み $(date '+%H:%M:%S UTC')"; return 0; }
    [ $(( $(date +%s) - t0 )) -gt "$lim" ] && { echo "★ ${lim} 秒で済まない($k/$#)→ 先に進む"; return 1; }
    sleep 60
  done
}
stop_pi() {  # π のレーンを setsid のグループごと止め、サーバ・収集器が消えるまで最大 2 分待つ
  local p a g left
  for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*) g=$(ps -o pgid= -p ${p#/proc/} | tr -d ' '); [ -n "$g" ] && kill -TERM -- -$g 2>/dev/null && echo "止めた: pgid $g";; esac; done
  for _ in $(seq 1 24); do
    sleep 5; left=""; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*|*policy_server.py*|*collect_dpo.py*) left="$left ${p#/proc/}";; esac; done
    [ -z "$left" ] && return 0
  done
  echo "★ 残り:$left"
}
echo "== r3x 4 段目 $(date '+%H:%M:%S UTC')"
wait_stamps 5400 r3e_r3memc45000_memG r3e_r3memc45000_memH r3e_pibase_r3mem_memG
$PY ~/r3x/r3mem_compare.py > ~/r3x/compare3.txt 2>&1; grep -A1 -E '^-- memG' ~/r3x/compare3.txt; grep -E '^-- mem[GH]\(' ~/r3x/compare3.txt
stop_pi
echo "== 2) seed 44・45 memV memW $(date '+%H:%M:%S UTC')"
cp ~/r3x/r3_pi.sh ~/r3x/launch_r3mem.sh /work/kit/oft_gpu/
R3MEM_SETS='memV memW' bash /work/kit/oft_gpu/launch_r3mem.sh
wait_stamps 5400 r3e_r3memc45000_memV r3e_r3memc45000_memW r3e_pibase_r3mem_memV r3e_pibase_r3mem_memW
$PY ~/r3x/r3mem_compare.py > ~/r3x/compare4.txt 2>&1; grep -A1 -E '^-- mem[VW]' ~/r3x/compare4.txt
stop_pi
( flock -w 900 9; parc-home-sync data-push > ~/r3x/push1.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
echo "== 3) T2 の残り(平均化 OFT、dgte_i0 の続き)$(date '+%H:%M:%S UTC')"
export DG_PASSES=0 DG_TRACKS=T2
bash /work/kit/oft_gpu/launch_r3dg.sh
echo "R3X_BOOT_DONE $(date '+%H:%M:%S UTC')"
