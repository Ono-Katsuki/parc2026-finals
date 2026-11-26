#!/bin/zsh
# ★ t3s3(10/10): T3 の追加学習用(r2t3f は 63k が頂点で、その後は掴んだまま時間切れが増える = 学習データへの合わせすぎ)。t3s2 と同じ作り方で
#   種だけ変えた新しい初期配置・見た目の手本(init 種 370〜373・先生 3800〜3803。cond3 の物差しは種 951)。63k から短く追加学習するのに使う。
# ★ t3s2(10/08 夕): 文献点検を受けて、見た目は毎回 3 つ重ねる(--vis-force)・init は種を変えて作り直し(tries 250)。cond3 の init は seed 951 で別物。
# 10/08 出題予測(ユーザーの指示): 運営と同じ作り方の初期状態(直立 + yaw 乱数 + 揺らぎ、make_init_synth.py)で T3 の手本を作り直す。
#   1) A/E 98 課題の init を 12 本ずつ合成(土台 = 順方向の人手デモの終わりの状態 work/t3x_base、直立の基準 = pool_human_l90)→ work/t3x_init_synth3
#   2) teacher_x --init-dir で手本(見た目の変種つき、離すまで)→ work/pool_t3s3 → HF_DATA2_USER。終了印 T3S3_DONE(work/logs/t3x_done.log)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
M=work/logs/t3x_done.log
T=(${(s:,:)$(cat work/teacher/synth_tasks_1008.txt)})
say "1) init の合成 ${#T} 課題 × 12"
for i in 0 1 2 3; do
  sub=(); for ((k=i+1; k<=${#T}; k+=4)); do sub+=(${T[k]}); done
  PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw nice -n 5 venv/bin/python work/make_init_synth.py --bddl-dir work/t3_train --base-dir work/t3x_base \
    --base-fallback work/t3x_base --human work/pool_human_l90 --out work/t3x_init_synth3 --tasks "${(j:,:)sub}" --n 12 --tries 250 --seed $((370+i)) \
    > work/logs/t3s3_init_$i.log 2>&1 &
done
wait
say "  init: $(ls work/t3x_init_synth3/*.pruned_init | wc -l | tr -d ' ') 課題 / ✗ $(grep -h '✗' work/logs/t3s3_init_[0-3].log | wc -l | tr -d ' ')"
say "2) 手本(init 合成 + 見た目の変種)"
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 MAGICK_HOME=/opt/homebrew
NAMES=$(ls work/t3x_init_synth3/*.pruned_init | xargs -n1 basename | sed 's/\.pruned_init$//' | grep -vE 'drawer|microwave|wine_bottle' | tr '\n' '|' | sed 's/|$//')
say "  対象 $(echo $NAMES | tr '|' '\n' | wc -l | tr -d ' ') 課題"
for i in 0 1 2 3; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|E" --exclude-bench /nonexistent --inits 12 --vis --vis-force \
    --init-dir work/t3x_init_synth3 --seed $((3800+i)) --shard $i/4 --out work/pool_t3s3 > work/logs/t3s3_$i.log 2>&1 &
done
wait
say "  生成の終わり: $(ls work/pool_t3s3/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / $(grep -h '===' work/logs/t3s3_[0-3].log | cut -c1-80 | tr '\n' ' ')"
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - work/pool_t3s3 <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/08 運営と同じ作り方の init + 見た目の変種)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} 一致={loc <= hf}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
  sleep 30
done
[ $ok = 1 ] && say "T3S3_DONE" >> $M || say "T3S3_ABORT" >> $M
say "おわり"
