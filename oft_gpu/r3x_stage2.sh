#!/bin/bash
# ★ 10/30 r3x の 2 段目(r3x_boot.sh の後半の差し替え)。記録 records/2026-10-30/r3x.md。
#   r3x_boot.sh を物差しの待ちの間に止めてから、~/r3x に置いて setsid で:
#   setsid nohup bash ~/r3x/r3x_stage2.sh >> ~/r3x/boot.log 2>&1 < /dev/null &
# 1) 頑健さの 6 つ(memS/N/M × r3mem 45k・π ベース)を待つ → 比較 → π のレーンを止める
# 2) π の後処理 3 つ(memR = RTC・memA = EMA 0.5・memB = 境界のブレンド 5)を r3mem 45k だけで(π ベースは測らない)→ 比較 → 止める
# 3) push → T2 の残りを平均化 OFT で(launch_r3dg.sh、DG_PASSES=0・DG_TRACKS=T2)→ R3X_BOOT_DONE(見張りの合図)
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
echo "== r3x 2 段目 $(date '+%H:%M:%S UTC')"
wait_stamps 7200 r3e_r3memc45000_memS r3e_r3memc45000_memN r3e_r3memc45000_memM r3e_pibase_r3mem_memS r3e_pibase_r3mem_memN r3e_pibase_r3mem_memM
$PY ~/r3x/r3mem_compare.py > ~/r3x/compare.txt 2>&1; grep -A5 -E '^-- mem[SNM]' ~/r3x/compare.txt
stop_pi
echo "== 2) π の後処理 memR memA memB $(date '+%H:%M:%S UTC')"
cp ~/r3x/r3_pi.sh ~/r3x/launch_r3mem.sh /work/kit/oft_gpu/
R3MEM_SETS='memR memA memB' R3MEM_BASE='' bash /work/kit/oft_gpu/launch_r3mem.sh
wait_stamps 5400 r3e_r3memc45000_memR r3e_r3memc45000_memA r3e_r3memc45000_memB
$PY ~/r3x/r3mem_compare.py > ~/r3x/compare2.txt 2>&1; grep -E '^-- mem[RAB]' ~/r3x/compare2.txt
stop_pi
( flock -w 900 9; parc-home-sync data-push > ~/r3x/push1.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
echo "== 3) T2 の残り(平均化 OFT、dgte_i0 の続き)$(date '+%H:%M:%S UTC')"
export DG_PASSES=0 DG_TRACKS=T2
bash /work/kit/oft_gpu/launch_r3dg.sh
echo "R3X_BOOT_DONE $(date '+%H:%M:%S UTC')"
