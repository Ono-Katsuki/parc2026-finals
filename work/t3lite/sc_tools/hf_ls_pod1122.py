import os, sys
from huggingface_hub import HfApi
for repo, tk in (("HF_MODELS_USER/parc2026-models", "models"), ("katsukiono/parc2026-box", "main")):
    api = HfApi(token=open(os.path.expanduser(f"~/.hf_token_{tk}")).read().strip())
    for rt in ("model", "dataset"):
        try:
            fs = [f for f in api.list_repo_tree(repo, path_in_repo="runs/pod1122", recursive=True, repo_type=rt) if hasattr(f, "size")]
            print(repo, rt, len(fs), "個", f"{sum(f.size for f in fs) / 1e9:.2f}GB")
            for f in fs: print("   ", f.path, f.size)
            break
        except Exception as e: print(repo, rt, "読めない", type(e).__name__)
