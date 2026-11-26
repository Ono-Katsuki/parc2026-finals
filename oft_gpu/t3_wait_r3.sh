#!/bin/bash
# ★ 10/31 r3t3g(OFT の T3)を r3t2m(π の 2 レーン)と同じ GPU で並走させる。記録 records/2026-10-30/r3x.md。
#   「T3 は π のレーンと同じセッションに重ねない」は 10/28 の私のメモで、π の学習が約 54GB という見積もりが前提だった(実測 20GB)→ 取り消し。
#   GPU の見積もり(MiB、全 97,887): r3t2m 学習 20,064 + T3 学習 約 50,000(R2 の r2t3f: 66,865 − 評価サーバ 16,904)+ π の評価サーバ 1 本 約 10,300 ≒ 80,400。
#   r3t1ms(学習 20GB・評価サーバ 3 本 31GB)と r3t2m の評価レーンの 3 本(31GB)は T3 と同時に載らない →
#   (1) r3t1ms が終わるのを待つ (2) r3t2m の評価レーンが評価していない時に止めて、並列 1 本(R3_EVAL_PAR=1)で起こし直す
#   (3) launch_r3t3.sh(box_chain の学習レーン。GPU 56GB の空きを待ってから学習、上限の 8 分前に deadline_guard が再開点と push)
#   前提: R2 のプール(pool_l90_replay)は ~/data/parc/pools_r2_<id> → /work への symlink に S3 から取り済み(~/data は空き 18GB で入らない)、
#   T3 の手本は /work/t3pools に先に取り済み(box_chain が照合し直す)。
#   usage: setsid nohup bash ~/r3x/t3_wait_r3.sh >> ~/data/parc/t3_wait.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc
say() { echo "$(date '+%m/%d %H:%M') t3_wait: $*"; }
for _ in $(seq 1 720); do grep -q R3T1MS_DONE "$P/r3t1ms.log" 2>/dev/null && break; sleep 60; done
grep -q R3T1MS_DONE "$P/r3t1ms.log" || { say "★ r3t1ms が 12h で終わらない → T3 を起こさない"; exit 1; }
say "r3t1ms 終わり → r3t2m の評価レーンが空くのを待つ"
lane_busy() { local k; for k in 0 1 2; do curl -s -o /dev/null -m 3 "http://127.0.0.1:$((8460 + k))/health" && return 0; done; return 1; }
in_group() {  # in_group <pgid> <文字列>: その組に文字列を含む命令の行がいるか
  local p a
  for p in /proc/[0-9]*; do
    [ "$(ps -o pgid= -p "${p#/proc/}" 2>/dev/null | tr -d ' ')" = "$1" ] || continue
    a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$2"*) return 0;; esac
  done
  return 1
}
while lane_busy; do sleep 60; done
EP=""
for p in /proc/[0-9]*; do
  a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$a" in "bash /work/kit/oft_gpu/r3_pi.sh"*) tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -qx 'LANE=eval' && EP=${p#/proc/};; esac
done
if [ -n "$EP" ]; then
  G=$(ps -o pgid= -p "$EP" | tr -d ' ')
  cp "/proc/$EP/environ" /work/evlane_env.bin
  if lane_busy || in_group "$G" collect_dpo || in_group "$G" policy_server; then say "★ 評価レーンが評価を始めていた → 止めずに、T3 も起こさない"; exit 1; fi
  kill -TERM -- "-$G"; sleep 5
  say "r3t2m の評価レーン(pid $EP・pgid $G)を止めた → 並列 1 本で起こし直す"
  "$HOME/venv_parc/bin/python" - <<'PY'
import os, subprocess
raw = open("/work/evlane_env.bin", "rb").read().decode(errors="replace").split("\0")
env = dict(kv.split("=", 1) for kv in raw if "=" in kv)
env["R3_EVAL_PAR"] = "1"
log = open(os.path.expanduser("~/data/parc/r3_eval.log"), "a")
p = subprocess.Popen(["bash", "/work/kit/oft_gpu/r3_pi.sh"], cwd="/work", env=env, stdin=subprocess.DEVNULL, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
print("  評価レーン pid", p.pid, "LANE", env.get("LANE"), "TAG", env.get("TAG"), "R3_EVAL_PAR", env["R3_EVAL_PAR"], flush=True)
PY
else
  say "(r3t2m の評価レーンが見つからない → そのまま)"
fi
say "T3 を起こす(launch_r3t3.sh、既定のレッグ r3t3g)"
cp /work/kit/oft_gpu/launch_r3t3.sh /work/ && bash /work/launch_r3t3.sh
say "T3_WAIT_DONE"
