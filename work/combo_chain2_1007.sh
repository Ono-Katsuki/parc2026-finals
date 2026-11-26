#!/bin/zsh
# 10/07 ユーザーの指示: 組み合わせの 2 回目(基タスクあたりさらに 8 組、seed 9、1 回目と同名の組は除く: LIBERO-90 719・LIBERO-plus 320)。
#   1 回目(combo_chain_1007.sh)の生成が終わったら始め、10:15 で打ち切り → 1 回目と同じプールへ足して HF_DATA2_USER へ → COMBO2_DONE(印は combo_marker が置く)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
M=work/logs/combo_1007_done.log
until grep -q "生成の終わり" work/logs/combo_chain_1007.log 2>/dev/null; do sleep 30; done
COMMON=(--cats "Composite" --variants 0 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --ris-approach --max-steps 300 --seed 9)
say "2 回目の開始"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90_combo9a.json "${COMMON[@]}" \
  --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_combo2_l90a --workdir /tmp/replay_wd_combo2_l90a > work/logs/combo2_l90a.log 2>&1 &
PA=$!
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90_combo9b.json "${COMMON[@]}" \
  --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_combo2_l90b --workdir /tmp/replay_wd_combo2_l90b > work/logs/combo2_l90b.log 2>&1 &
PB=$!
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc_lp_combo9.json "${COMMON[@]}" \
  --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
  --exclude work/evalcfg/t2col_tasks.txt --exclude work/evalcfg/t2colB_tasks.txt --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_combo2_lp --workdir /tmp/replay_wd_combo2_lp > work/logs/combo2_lp.log 2>&1 &
PL=$!
( while [ "$(date +%H%M)" -lt 1015 ]; do kill -0 $PA $PB $PL 2>/dev/null || exit 0; sleep 30; done
  say "10:15 → 打ち切り"; kill $PA $PB $PL 2>/dev/null ) &
WD=$!
wait $PA $PB $PL 2>/dev/null
kill $WD 2>/dev/null
say "2 回目の生成の終わり: l90a $(ls work/pool_combo2_l90a/*.npz(N) | wc -l | tr -d ' ')・l90b $(ls work/pool_combo2_l90b/*.npz(N) | wc -l | tr -d ' ')・lp $(ls work/pool_combo2_lp/*.npz(N) | wc -l | tr -d ' ')"
# 1 回目の上げが終わってから足す(同じプールを 2 本で同時に上げない)
until grep -qE "COMBO_DONE|COMBO_ABORT" $M 2>/dev/null; do sleep 30; done
mkdir -p work/pool_combo_l90 work/pool_combo_lp
for f in work/pool_combo2_l90a/*.npz(N) work/pool_combo2_l90b/*.npz(N); do [ -e work/pool_combo_l90/${f:t} ] || mv "$f" work/pool_combo_l90/; done
for f in work/pool_combo2_lp/*.npz(N); do [ -e work/pool_combo_lp/${f:t} ] || mv "$f" work/pool_combo_lp/; done
ok=1
for d in work/pool_combo_l90 work/pool_combo_lp; do
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" <<'PY' && break
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 組み合わせ 2 回目)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
    [ $try = 3 ] && ok=0; sleep 30
  done
done
[ $ok = 1 ] && say "COMBO2_DONE" >> $M || say "COMBO2_ABORT" >> $M
say "終わり"
