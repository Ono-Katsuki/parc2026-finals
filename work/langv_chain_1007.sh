#!/bin/zsh
# 10/07 ユーザーの指示: T3 の「新しい指示の組み合わせ」向けに、LIBERO-plus の言葉の変種(Language Instructions、1,537 変種)の人手再生を足す。
#   基タスクあたり 8 変種 × 5 本、sim 1 本(組み合わせの 3 本と並走)、10:15 で打ち切り → HF_DATA2_USER の pool_lang_lp → LANGV_DONE
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
M=work/logs/combo_1007_done.log
say "開始"
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Language Instructions" \
  --variants 8 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 --seed 11 \
  --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
  --exclude work/evalcfg/t2col_tasks.txt --exclude work/evalcfg/t2colB_tasks.txt --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_lang_lp --workdir /tmp/replay_wd_langv > work/logs/langv_lp.log 2>&1 &
PL=$!
( while [ "$(date +%H%M)" -lt 1015 ]; do kill -0 $PL 2>/dev/null || exit 0; sleep 30; done; say "10:15 → 打ち切り"; kill $PL 2>/dev/null ) &
WD=$!
wait $PL 2>/dev/null; kill $WD 2>/dev/null
say "生成の終わり: $(ls work/pool_lang_lp/*.npz(N) | wc -l | tr -d ' ') ファイル"
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - work/pool_lang_lp <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 言葉の変種の人手再生、T3 向け)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
  sleep 30
done
[ $ok = 1 ] && say "LANGV_DONE" >> $M || say "LANGV_ABORT" >> $M
say "終わり"
