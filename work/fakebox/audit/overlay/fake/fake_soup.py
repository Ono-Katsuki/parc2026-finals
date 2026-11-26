import sys, os, json
o = sys.argv[sys.argv.index("--out") + 1]; a = sys.argv[sys.argv.index("--a") + 1]
assert os.path.isfile(os.path.join(a, "adapter_model.safetensors")), f"adapter missing {a}"
import time; time.sleep(float(os.environ.get("FAKE_SOUP_SLEEP") or 0)); os.makedirs(o, exist_ok=True); open(os.path.join(o, "config.json"), "w").write(json.dumps({"from": a}))
for f in ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt"): open(os.path.join(o, f), "w").write("x")
print("soup 完了 →", o)
