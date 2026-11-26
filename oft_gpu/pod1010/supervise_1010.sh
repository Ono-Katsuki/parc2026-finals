#!/bin/bash
# 10/10 Pod 側の見張り(10/10 01:07 の再起動を 5 時間見逃した反省)。/post_start.sh から起動され、コンテナが再起動しても戻ってくる。
#   2 分ごとに: 仕事のスクリプトが居なくて、済みの印が無ければ起こし直す(仕事の側は何度走っても同じ所に戻る形)。
#   仕事の並び: T1(rp_t1l90_1010.sh → T1_DONE)→ T3(rp_t3ft_1010.sh があれば → T3_DONE)。
W=/workspace/w; K=$W/kit/oft_gpu/pod1010
log() { echo "$(date '+%m/%d %H:%M') $*"; }
log "見張り開始(pid $$)"
while :; do
  if [ ! -f "$W/T1_DONE" ]; then job=rp_t1l90_1010.sh; out=$W/run_t1l90.log
  elif [ -f "$K/rp_t3ft_1010.sh" ] && [ ! -f "$W/T3_DONE" ]; then job=rp_t3ft_1010.sh; out=$W/run_t3ft.log
  else job=""; fi
  if [ -n "$job" ] && ! ps -eo args | grep -v grep | grep -q "bash $K/$job"; then
    c=$(cat "$W/tries_$job" 2>/dev/null || echo 0); c=$((c + 1)); echo $c > "$W/tries_$job"
    if [ $c -gt 6 ]; then log "★ $job を 6 回起こしても終わらない → 諦める(GAVE_UP、GPU を空回りさせない)"; touch "$W/GAVE_UP"; exit 1; fi
    log "起こす $job($c 回目)"; setsid nohup bash "$K/$job" >> "$out" 2>&1 < /dev/null &
  fi
  # データレーン(CPU)は GPU の仕事と並走: rp_t3data_1010.sh が居なくて T3DATA_DONE が無ければ起こす
  if [ -f "$K/rp_t3data_1010.sh" ] && [ ! -f "$W/T3DATA_DONE" ] && ! ps -eo args | grep -v grep | grep -q "bash $K/rp_t3data_1010.sh"; then
    c=$(cat "$W/tries_data" 2>/dev/null || echo 0); c=$((c + 1)); echo $c > "$W/tries_data"
    if [ $c -le 4 ]; then log "起こす rp_t3data_1010.sh($c 回目)"; setsid nohup bash "$K/rp_t3data_1010.sh" >> "$W/run_t3data.log" 2>&1 < /dev/null &
    elif [ $c = 5 ]; then log "★ データレーンを 4 回起こしても終わらない → 諦める"; fi
  fi
  sleep 120
done
