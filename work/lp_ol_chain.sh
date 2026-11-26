#!/bin/zsh
# LIBERO-plus の物体配置(Objects Layout、追加型 _add_)で人手デモを再生する(2026-09-30、ユーザーの指示)。
#   R2 のプールでは物体配置が最少のカテゴリ(均等配合の上限を決める)で、解ける 37 基タスクのうち 12 に 1 本も無く、人手デモは 0 本だった。
#   追加物体は変種の init(着地済み)、元の物体とロボットはデモの値を関節名で移す(replay_fast の _add_ 処理)。試走 8/20 採用、画像で追加物体と達成を確認。
#   移動型(_level_sample)は人手デモの init だと物体が元の位置に戻るので使わない(replay_fast が弾く。移動型は shift_replay で作る)。
#   1a) データが無い 12 基タスク(work/evalcfg/lp_ol_missing_bases.txt): 20 変種 × 8 本
#   1b) 残りの 25 基タスク(lp_ol_other_bases.txt): 8 変種 × 5 本
#   2)  HF_DATA2_USER へ上げて本数を照合(マニフェストと kit は後続のチェーンが作り直す)
#   RIS のチェーンと並べて走らせる(試走で RIS 側の遅れは 3〜4 割、合計の処理量は増える)。gap_chain は replay_fast が止まるまで待つ。
#   nohup zsh work/lp_ol_chain.sh >> work/logs/lp_ol_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
RULER_LP=(--exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt
          --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv)
say "開始"

say "1a) 物体配置のデータが無い 12 基タスク(20 変種 × 8 本)"
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Objects Layout" \
  --variants 20 --per-task 8 --demo-rotate --speeds 1.0 --mode open --only "$(paste -sd'|' work/evalcfg/lp_ol_missing_bases.txt)" \
  "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_hrep_ol --workdir /tmp/replay_wd_ol1 --seed 21 > work/logs/hrep_ol_miss.log 2>&1
say "   $(tail -1 work/logs/hrep_ol_miss.log)"

say "1b) 残りの 25 基タスク(8 変種 × 5 本)"
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Objects Layout" \
  --variants 8 --per-task 5 --demo-rotate --speeds 1.0 --mode open --only "$(paste -sd'|' work/evalcfg/lp_ol_other_bases.txt)" \
  "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_hrep_ol --workdir /tmp/replay_wd_ol2 --seed 22 > work/logs/hrep_ol_rest.log 2>&1
say "   $(tail -1 work/logs/hrep_ol_rest.log)"

say "2) HF_DATA2_USER へ"
d=work/pool_hrep_ol; name=${d:t}
[ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; exit 1; }
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset",
                  commit_message=f"add {name}(LIBERO-plus の物体配置 追加型の人手再生)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if hf == loc else 1)
PY
  say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
done
[ "$ok" = 1 ] || { say "★ $name を上げられなかった"; exit 1; }
say "LP_OL_DONE $(ls $d/*.npz | wc -l | tr -d ' ') ファイル"
