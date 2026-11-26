#!/bin/zsh
# f5rep(T1/T2 提出、T2 1位)に「同じ画・違う指示」を投げて行動が変わるかを見る(2026-09-09)。
#   rollout しないので数分で終わる。終わったら 15GB を消して枠を返す。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "f5rep を展開"
rm -rf work/langzip; mkdir -p work/langzip
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/langzip || { say "★ 展開失敗"; exit 1; }
say "  空き $(df -g / | tail -1 | awk '{print $4}')GB / サーバ起動"
work/venv_oft/bin/python work/langzip/policy_server.py --port 8014 > work/logs/srv_lang.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:8014/ && break
  grep -q Traceback work/logs/srv_lang.log && { say "★ 起動失敗"; tail -12 work/logs/srv_lang.log; exit 1; }
  sleep 5
done
say "検査開始"
venv/bin/python work/probe_lang_sensitivity.py --server-url http://127.0.0.1:8014 \
  --pairs 12 --out work/logs/lang_probe_f5rep.json 2>&1 | grep -vE "gym|Gymnasium|migration|robosuite WARNING"
kill $SRV 2>/dev/null; sleep 5
rm -rf work/langzip
echo "$(date '+%Y-%m-%d %H:%M') rm work/langzip (15GB、f5rep の展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt
say "LANG_PROBE_DONE 空き $(df -g / | tail -1 | awk '{print $4}')GB"
