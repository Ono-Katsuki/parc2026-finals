#!/bin/zsh
# 10/07 ユーザーの指示: T3 向けレッグ r2t3x に入れる摂動の組み合わせ(照明/背景 × カメラ × RIS × ノイズ)の人手再生。
#   09/30 の gap_chain と同じ設定(replay_fast --cats Composite --variants 0 --per-task 5 --demo-rotate --speeds 1.0 --mode open --ris-approach)、
#   一覧は基タスクあたり 8 組(LIBERO-90 720 = 2 本に分割、LIBERO-plus 320、物差しの id は除く)。sim 3 本並走(1 本 4.5GB)。
#   box の r2t3x は 10:30 頃に始まるので、09:40 で打ち切ってそこまでの分を HF_DATA2_USER へ上げる(replay_fast は 1 変種ずつ書くので途中でも使える)。終了印 work/logs/combo_1007_done.log
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
M=work/logs/combo_1007_done.log
COMMON=(--cats "Composite" --variants 0 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --ris-approach --max-steps 300 --seed 7)
say "開始"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90_combo8a.json "${COMMON[@]}" \
  --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_combo_l90a --workdir /tmp/replay_wd_combo_l90a > work/logs/combo_l90a.log 2>&1 &
PA=$!
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90_combo8b.json "${COMMON[@]}" \
  --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_combo_l90b --workdir /tmp/replay_wd_combo_l90b > work/logs/combo_l90b.log 2>&1 &
PB=$!
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc_lp_combo8.json "${COMMON[@]}" \
  --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
  --exclude work/evalcfg/t2col_tasks.txt --exclude work/evalcfg/t2colB_tasks.txt --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_combo_lp --workdir /tmp/replay_wd_combo_lp > work/logs/combo_lp.log 2>&1 &
PL=$!
say "pid l90a $PA / l90b $PB / lp $PL"
# 09:40 で打ち切り
( while [ "$(date +%H%M)" -lt 0940 ]; do kill -0 $PA $PB $PL 2>/dev/null || exit 0; sleep 30; done
  say "09:40 → 打ち切り"; kill $PA $PB $PL 2>/dev/null ) &
WD=$!
wait $PA $PB $PL 2>/dev/null
kill $WD 2>/dev/null
say "生成の終わり: l90a $(ls work/pool_combo_l90a/*.npz 2>/dev/null | wc -l | tr -d ' ')・l90b $(ls work/pool_combo_l90b/*.npz 2>/dev/null | wc -l | tr -d ' ')・lp $(ls work/pool_combo_lp/*.npz 2>/dev/null | wc -l | tr -d ' ') ファイル"
mkdir -p work/pool_combo_l90
for f in work/pool_combo_l90a/*.npz(N) work/pool_combo_l90b/*.npz(N); do mv "$f" work/pool_combo_l90/; done
upload_pool() {  # upload_pool <dir>: HF_DATA2_USER へ上げて本数を照合(3 回まで)
  local d=$1 name=${1:t} try
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; return 1; }
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && return 0
import os, sys, glob
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 組み合わせ摂動、T3 向け)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
    sleep 30
  done
  return 1
}
ok=1
for d in work/pool_combo_l90 work/pool_combo_lp; do upload_pool $d || ok=0; done
[ $ok = 1 ] && say "COMBO_DONE" >> $M || say "COMBO_ABORT" >> $M
say "終わり"
