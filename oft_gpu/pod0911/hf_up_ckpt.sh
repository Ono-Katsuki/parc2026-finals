#!/bin/bash
# usage: hf_up_ckpt.sh <step>  — runs/t3synth_s0/ckpt_<step> を HF parc2026-box runs/t3synth/ckpt_<step> へ
export HF_TOKEN=$(tr "\0" "\n" < /proc/1/environ | grep "^HF_TOKEN=" | cut -d= -f2-)
/workspace/w2/venv_parc/bin/python - "$1" <<"PY"
import sys
from huggingface_hub import upload_folder
s=sys.argv[1]
upload_folder(repo_id="katsukiono/parc2026-box", repo_type="dataset",
  folder_path=f"/workspace/w2/runs/t3synth_s0/ckpt_{s}", path_in_repo=f"runs/t3synth/ckpt_{s}")
print("HF_UP_OK", s)
PY
