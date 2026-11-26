#!/bin/zsh
# LIBERO-90 の Objects Layout 変種で人手デモを再生する(2026-09-29)。
# 変種の生成(l90_objects_layout.py)と人手デモの取得・変換(l90_fetch_convert.sh)の完了を待つ。
# 各基タスクの _add_4 は物差し l90r_ol 用に取り置き、学習データから外す。残り 3 変種 × 16 本 = 48 デモ。
#   nohup zsh work/l90_ol_replay_chain.sh >> work/logs/l90_ol_replay_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say "待機: OL 変種の生成と人手デモの取得"
# ★ grep -q + pipefail は待たずに抜ける(09/29 に踏んだ)。出力を捨てる形にする
while ps -axo command | grep -E "l90_objects_layou[t].py|l90_fetch_conver[t].sh" > /dev/null; do sleep 60; done
./venv/bin/python - <<'PY'
import json
tc = json.load(open("work/evalcfg/tc_l90.json"))["libero_90x"]
ol = [t["name"] for t in tc if t["category"] == "Objects Layout"]
ruler = [n for n in ol if n.endswith("_add_4")]
open("work/evalcfg/l90r_ol_tasks.txt", "w").write("\n".join(ruler) + "\n")
print(f"OL 変種 {len(ol)} / 物差し用に取り置き {len(ruler)}")
PY
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Objects Layout" --variants 3 --per-task 16 --demo-rotate --speeds 1.0 --mode open \
  --exclude work/evalcfg/l90r_ol_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_l90_replay_ol --workdir /tmp/replay_wd_l90ol --seed 2 > work/logs/l90_replay_ol.log 2>&1
tail -2 work/logs/l90_replay_ol.log
say "L90_OL_REPLAY_DONE $(ls work/pool_l90_replay_ol/*.npz 2>/dev/null | wc -l | tr -d ' ') ファイル"
