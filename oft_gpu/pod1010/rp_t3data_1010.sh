#!/bin/bash
# 10/10 Pod のデータレーン(ユーザーの指示): T3 の追加学習用の手本 pool_t3s3 を CPU 16 本で。
#   作り方は work/teacher/t3s2_run.sh と同じ(運営と同じ作り方の init 合成 → teacher_x --vis --vis-force、離すまで)、種だけ新しく(init 370〜385・先生 3800〜3815)。
#   道具は katsukiono code/t3data_1010.tar(work の py・teacher の py と人手区間 hphase・t3x_base・pool_human_l90・t3_train・evalcfg・oft の py)を $W/t3d に展開して使う。
#   GPU の学習と並走(sim は CPU、描画は EGL)。終わったら HF_DATA2_USER/parc2026-data2 pool_t3s3 へ上げて T3DATA_DONE。
set -uo pipefail
W=/workspace/w; D=$W/t3d; LP=$W/LIBERO-plus; TOK=/workspace/tok; PY=$W/venv_eval/bin/python; N=16
export HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/workspace/hf
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PYTHONPATH="$LP:$D" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05
log() { echo "$(date '+%m/%d %H:%M') $*"; }
[ -f "$W/T3DATA_DONE" ] && { log "済み"; exit 0; }
until [ -f "$HOME/.libero/config.yaml" ] && ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1; do sleep 30; done   # T1 側の準備(apt・EGL・設定)を待つ
log "1) 道具"
if [ ! -f "$D/work/make_init_synth.py" ]; then
  mkdir -p "$D" && HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python -c "
import os; from huggingface_hub import hf_hub_download
print(hf_hub_download('katsukiono/parc2026-box','code/t3data_1010.tar',repo_type='dataset',local_dir='/workspace/dl',token=os.environ['HF_TOKEN']))" > /tmp/t3d_path || exit 1
  tar xf "$(tail -1 /tmp/t3d_path)" -C "$D" || exit 1
fi
mkdir -p "$HOME/dev/PARC2026_final"; [ -d "$HOME/dev/PARC2026_final/compe" ] || { mkdir -p /tmp/tp && tar xf "$W/t3pack.tar" -C /tmp/tp && cp -r /tmp/tp/fin/. "$HOME/dev/PARC2026_final/"; }
cd "$D"
for m in pipeline compe; do [ -d "$W/kit/$m" ] && [ ! -e "$D/$m" ] && ln -s "$W/kit/$m" "$D/$m"; done   # ★ 10/10 teacher_x.make_env は pipeline.config を読む(t3data.tar に入れ忘れ → 全課題 ModuleNotFoundError)
T=$(tr -d '\n' < work/teacher/synth_tasks_1008.txt); IFS=, read -ra TA <<< "$T"
log "2) init の合成 ${#TA[@]} 課題 × 12、$N 本並列"
if [ ! -f "$W/T3DATA_INIT" ]; then
  for i in $(seq 0 $((N - 1))); do
    sub=(); for ((k=i; k<${#TA[@]}; k+=N)); do sub+=("${TA[k]}"); done
    [ ${#sub[@]} -gt 0 ] || continue
    nice -n 5 "$PY" work/make_init_synth.py --bddl-dir work/t3_train --base-dir work/t3x_base --base-fallback work/t3x_base --human work/pool_human_l90 \
      --out work/t3x_init_synth3 --tasks "$(IFS=,; echo "${sub[*]}")" --n 12 --tries 250 --seed $((370 + i)) > "$W/logs/t3s3_init_$i.log" 2>&1 &
  done
  wait; touch "$W/T3DATA_INIT"
fi
log "  init $(ls work/t3x_init_synth3/*.pruned_init 2>/dev/null | wc -l) 課題 / ✗ $(cat "$W"/logs/t3s3_init_*.log | grep -c '✗')"
NAMES=$(ls work/t3x_init_synth3/*.pruned_init | xargs -n1 basename | sed 's/\.pruned_init$//' | grep -vE 'drawer|microwave|wine_bottle' | tr '\n' '|' | sed 's/|$//')
"$PY" -c "import sys; sys.argv=['x']; sys.path.insert(0,'work/teacher'); import teacher_x as TX; from pathlib import Path; TX.make_env(Path('work/t3_train/A_KITCHEN_SCENE1_put_the_black_bowl_on_the_plate.bddl')); print('ENV_OK')" 2>&1 | grep -q ENV_OK || { log "★ 環境を作れない(make_env)"; exit 1; }
log "3) 手本 $(echo "$NAMES" | tr '|' '\n' | wc -l) 課題、$N 本並列"
for i in $(seq 0 $((N - 1))); do
  nice -n 5 "$PY" work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|E" --exclude-bench /nonexistent --inits 12 --vis --vis-force \
    --init-dir work/t3x_init_synth3 --seed $((3800 + i)) --shard $i/$N --out work/pool_t3s3 > "$W/logs/t3s3_$i.log" 2>&1 &
done
wait
log "  手本 $(ls work/pool_t3s3/*.npz 2>/dev/null | wc -l) 本 / 成功の内訳: $(grep -h '===' "$W"/logs/t3s3_*.log | grep -oE '[0-9]+/[0-9]+ 成功' | tr '\n' ' ')"
HF_TOKEN=$(cat "$TOK/data2") /workspace/vb/bin/python - "$D/work/pool_t3s3" <<'PY' || { log "★ 上げ失敗(手元に残す)"; }
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=sys.argv[1], path_in_repo="pool_t3s3", repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message="add pool_t3s3 (10/10 T3 追加学習用、新しい種)")
print("  HF_DATA2_USER へ", flush=True)
PY
nn=$(ls work/pool_t3s3/*.npz 2>/dev/null | wc -l)
[ "$nn" -ge 50 ] || { log "★ 手本が $nn 本しか無い → 完了にしない"; exit 1; }
touch "$W/T3DATA_DONE"; log "T3DATA_DONE($nn 本)"
