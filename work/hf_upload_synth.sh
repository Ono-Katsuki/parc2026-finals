#!/bin/zsh
# data_t3oft_synth(3.9GB)を HF dataset katsukiono/parc2026-box の pools/data_t3oft_synth/ へ上げる。
# トークンは Mac の HF ログイン(hf auth login)に依存。hf_transfer で多重接続。
cd ~/dev/PARC2026_pre
export HF_HUB_ENABLE_HF_TRANSFER=1
venv/bin/python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
print("whoami:", api.whoami()["name"])
api.upload_large_folder(folder_path="work/hf_stage", repo_id="katsukiono/parc2026-box", repo_type="dataset",
                        allow_patterns=["*.npz", "*.json", "*.md"], num_workers=4, print_report=True)
print("HF_UPLOAD_DONE")
PY
