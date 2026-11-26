"""build_sub2 の代わり(~/Downloads の R1 zip が読めなくなったため): R1 zip を展開した work/f5rep27000_srv を土台に zip を作る。
使い方: build_sub3.py <焼いた policy dir または -> <policy_server.py> <出力 zip>。__pycache__・.DS_Store は入れない。焼いた分割は詰めたら消す。"""
import zipfile, os, sys, glob
base = os.path.expanduser("~/dev/PARC2026_pre/work/f5rep27000_srv"); bake, srv, dst = sys.argv[1:4]
HEADS = ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt")
new = {"policy_server.py": srv}
if bake != "-":
    for f in sorted(glob.glob(f"{bake}/model-*.safetensors")) + [f"{bake}/model.safetensors.index.json"]:
        new[f"model_weights/policy/{os.path.basename(f)}"] = f
    for h in HEADS:
        new[f"model_weights/{h}"] = f"{bake}/{h}"
assert all(os.path.exists(p) for p in new.values())
files = []
for root, dirs, fs in os.walk(base, followlinks=True):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in fs:
        if f == ".DS_Store" or f.endswith(".pyc"): continue
        p = os.path.join(root, f); rel = os.path.relpath(p, base)
        if rel in new: continue
        if bake != "-" and ((rel.startswith("model_weights/policy/model-") and rel.endswith(".safetensors")) or rel == "model_weights/policy/model.safetensors.index.json"): continue
        files.append((rel, p))
with zipfile.ZipFile(dst, "w", allowZip64=True) as zo:
    for rel, p in sorted(files):
        zo.write(p, rel, compress_type=zipfile.ZIP_STORED if rel.endswith((".safetensors", ".pt")) else zipfile.ZIP_DEFLATED)
    for name, path in new.items():
        zo.write(path, name, compress_type=zipfile.ZIP_STORED)
        if name.endswith(".safetensors"): os.remove(path)
print("ok", os.path.getsize(dst), len(files) + len(new), "files")
