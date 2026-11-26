#!/bin/zsh
# v2: 同じ画に「別の物体を指す指示」を投げる。v1(A/E 対比)は最初の局面が同一で判定不能だった。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "f5rep を展開"
rm -rf work/langzip; mkdir -p work/langzip
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/langzip || { say "★ 展開失敗"; exit 1; }
work/venv_oft/bin/python work/langzip/policy_server.py --port 8014 > work/logs/srv_lang2.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:8014/ && break
  grep -q Traceback work/logs/srv_lang2.log && { say "★ 起動失敗"; tail -12 work/logs/srv_lang2.log; exit 1; }
  sleep 5
done
say "検査開始(空き $(df -g / | tail -1 | awk '{print $4}')GB)"
venv/bin/python -u work/probe_lang_v2.py --server-url http://127.0.0.1:8014 --tasks 10 --roll 20 \
  2>&1 | grep -vE "gym|Gymnasium|migration|robosuite WARNING"
kill $SRV 2>/dev/null; sleep 5
rm -rf work/langzip
echo "$(date '+%Y-%m-%d %H:%M') rm work/langzip (15GB、f5rep の展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt
say "LANG_PROBE2_DONE 空き $(df -g / | tail -1 | awk '{print $4}')GB"
