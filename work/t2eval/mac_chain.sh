#!/bin/zsh
# ★ 11/02 夜 T2 r3t2m4 の ckpt を Mac で順に memG で測る(ユーザーは就寝)。記録 records/2026-10-30/r3x.md。
#   (0) 80k(res_r3t2m3c80000)の測り終わりを待つ(同じ Mac で π を 2 本動かさない。RAM 24GB)
#   (1) 順に: HF pi/r3/r3t2m4/expert_<step> が上がるのを待って取る(1.39GB)→ rebuild_from_expert.py で 80k の重みを土台に組み立て直す
#       (expert 以外の digest が一致しなければ止まる)→ mac_memg.sh → 80k と対で比べる(pair_compare.py)→ 組み立てた重みは消す(空きが 14GB しかない)
#   usage: nohup zsh work/t2eval/mac_chain.sh 41000 30750 20500 > work/t2eval/mac_chain.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
R=work/t2eval; PY=./venv/bin/python
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_chain: $*"; }
say "待つ: 80k の memG"
until [ -f $R/res_r3t2m3c80000/DONE ]; do
  pgrep -f "mac_memg.sh r3t2m3c80000" > /dev/null || { [ -f $R/res_r3t2m3c80000/DONE ] || { say "★ 80k の評価が DONE なしで終わった"; break; }; }
  sleep 60
done
[ -f $R/res_r3t2m3c80000/DONE ] && $PY oft_gpu/pair_compare.py $R/res_r3t2m3c80000 $R/res_r3t2m3c80000 $R/r3t2m3_memE.txt --names 80k,80k 2>&1 | head -3
for step in "$@"; do
  name=r3t2m4c$step; [ -f $R/res_$name/DONE ] && { say "$name は測り済み"; continue; }
  say "待つ: HF expert_$step"
  for i in $(seq 1 240); do
    HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY - $step <<'PY' && break
import os, sys
from huggingface_hub import HfApi
fs = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files("HF_MODELS_USER/parc2026-models", repo_type="dataset")
sys.exit(0 if f"pi/r3/r3t2m4/expert_{sys.argv[1]}/MANIFEST.json" in fs else 1)
PY
    sleep 60
  done
  say "取る expert_$step"
  rm -rf $R/exp_dl
  HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY - $step $R/exp_dl <<'PY' || { say "★ expert_$step を取れない"; continue; }
import os, sys
from huggingface_hub import snapshot_download
s, d = sys.argv[1], sys.argv[2]
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=[f"pi/r3/r3t2m4/expert_{s}/*"], local_dir=d, token=os.environ["HF_TOKEN"])
print("ok", sorted(os.listdir(f"{d}/pi/r3/r3t2m4/expert_{s}")))
PY
  say "組み立て直す $name(土台 80k)"
  rm -rf $R/policy_$name
  $PY oft_gpu/rebuild_from_expert.py --base $R/policy_80k --expert $R/exp_dl/pi/r3/r3t2m4/expert_$step --out $R/policy_$name 2>&1 | tail -4
  rm -rf $R/exp_dl
  [ -f $R/policy_$name/model.safetensors ] || { say "★ 組み立てに失敗 → 飛ばす"; continue; }
  zsh $R/mac_memg.sh $name $R/policy_$name > $R/memg_$name.log 2>&1
  tail -2 $R/memg_$name.log
  if [ -f $R/res_$name/DONE ] && [ -f $R/res_r3t2m3c80000/DONE ]; then
    say "対の比べ $name vs 80k"
    $PY oft_gpu/pair_compare.py $R/res_$name $R/res_r3t2m3c80000 $R/r3t2m3_memE.txt --names ${step},80k 2>&1 | tail -6 | tee -a $R/compare.txt
  fi
  rm -rf $R/policy_$name
done
say "MAC_CHAIN_DONE"
