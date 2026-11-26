#!/bin/bash
# ★ 11/04 T3 の位置当てを Qwen3.5-4B で(ユーザーの指示)。T2 の学習・判定と重ねて回す(GPU 約 12GB・sim 4 本)。
#   1) 正解付きの例: u55 と重ならない 78 課題 × 8 回を、きれい 1 種 + 摂動を重ねた 3 種(--cond-hard、EGL なので照明も描ける)
#   2) 試験: u40 のきれい・摂動(--cond-hard --cond-seed 951)
#   3) 4B + LoRA(vlm_ft2.py)→ 試験。素の 4B も同じ問いで。結果は /work/t3g/result.txt と HF
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; G=/work/t3g; cd $G
say() { echo "$(date -u '+%m/%d %H:%M:%S') t3g: $*"; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1 \
       PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus
# 本選リポ(eval_t3_policy の compe.t3)
if [ ! -d /work/finrepo/compe/t3 ]; then
  HF_TOKEN=$(cat $P/.hf_token_main) $PY -c "from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box','code/finrepo.tar.zst',repo_type='dataset',local_dir='/work/dl'))" > /work/dl/fr.txt
  mkdir -p /work/finrepo && tar --zstd --no-same-owner -xf "$(cat /work/dl/fr.txt)" -C /work/finrepo
  [ -d /work/finrepo/compe/t3 ] || { sub=$(ls -d /work/finrepo/*/ | head -1); mv "$sub"* /work/finrepo/; }
fi
$PY $K/work/t3lite/dump_srv.py $G/live.png > $G/dump.log 2>&1 &
SRV=$!; sleep 5
dump() {  # dump <出力> <bddl dir> <episodes> <追加の引数...>
  local out=$1 bd=$2 ep=$3; shift 3
  [ "$(ls $out 2>/dev/null | wc -l)" -gt 0 ] && { say "$out は作成済み"; return; }
  PARC_T3_GT_DUMP=$out $PY $K/work/eval_t3_policy.py --meta $K/work/t3_train/BENCH.json --server-url http://127.0.0.1:8690 --max-steps 1 --limit 0 \
     --bddl-dir $bd --episodes $ep --out $G/gt_$(basename $out).json "$@" > $G/gt_$(basename $out).log 2>&1
  say "$out: $(ls $out | wc -l) 枚"
}
say "試験の画面"
dump $G/gt_u40 $K/work/t3_u55 2 --init-dir $K/work/t3_u55_init
dump $G/gt_u40c $K/work/t3_u55 2 --init-dir $K/work/t3_u55_init --cond-hard --cond-seed 951
say "学習の画面(4 本並列)"
dump $G/gt_tr0 $K/work/t3lite/gtr_bddl 8 &
dump $G/gt_trc1 $K/work/t3lite/gtr_bddl 8 --cond-hard --cond-seed 101 &
dump $G/gt_trc2 $K/work/t3lite/gtr_bddl 8 --cond-hard --cond-seed 102 &
dump $G/gt_trc3 $K/work/t3lite/gtr_bddl 8 --cond-hard --cond-seed 103 &
wait %2 %3 %4 %5 2>/dev/null
kill $SRV 2>/dev/null
NEX=$(ls $G/gt_tr0 $G/gt_trc1 $G/gt_trc2 $G/gt_trc3 | grep -c npz); say "学習の例 $NEX 枚"
[ "$NEX" -ge 1000 ] && [ "$(ls $G/gt_u40 | wc -l)" = 80 ] || { say "★ 画面が足りない(学習 $NEX・試験 $(ls $G/gt_u40 | wc -l))→ 止める"; exit 1; }
cd $K
M=Qwen/Qwen3.5-4B
{ for t in gt_u40 gt_u40c; do $PY work/t3lite/vlm_ground2.py $M rot180 --gt $G/$t 2>&1 | grep -E "Qwen/|秒/枚"; done; } | tee -a $G/result.txt
$PY work/t3lite/vlm_ft2.py $M $G/ft_q4b --epochs 2 --data $G/gt_tr0,$G/gt_trc1,$G/gt_trc2,$G/gt_trc3 2>&1 | grep -E "学習の例|step [0-9]*00/|FT_DONE|Error|Traceback" | tee -a $G/ft.log
{ for t in gt_u40 gt_u40c; do $PY work/t3lite/vlm_ground2.py $M rot180 --adapter $G/ft_q4b --gt $G/$t 2>&1 | grep -E "Qwen/|秒/枚"; done; } | tee -a $G/result.txt
HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path='$G/ft_q4b', path_in_repo='t3lite/ft_q4b', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1103 Qwen3.5-4B LoRA pick/place')
api.upload_file(path_or_fileobj='$G/result.txt', path_in_repo='t3lite/ft_q4b_result.txt', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')
print('HF_OK')" && say "LoRA → HF t3lite/ft_q4b"
[ -f $G/ft_q4b/adapter_model.safetensors ] && [ "$(grep -c "+LoRA.*pick" $G/result.txt)" -ge 2 ] && say "T3G_DONE" || say "★ T3G 失敗(LoRA か試験の結果が無い)"
