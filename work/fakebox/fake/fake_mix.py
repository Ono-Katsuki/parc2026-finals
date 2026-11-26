import sys, os, json
args = sys.argv[1:]; out = args[args.index("--out") + 1]; meta = args[args.index("--meta-out") + 1]
srcs = args[args.index("--sources") + 1].split(",") if "--sources" in args else []
if "--dry" in args: print("★ 均等配合: ... → cap=100"); sys.exit(0)
os.makedirs(os.path.join(out, "human"), exist_ok=True)
sel = {f"{os.path.basename(s)}__f{i}.npz": {"0": 1} for i, s in enumerate(srcs)}
if "--mode-major" in args: sel.pop(next(iter(sel)), None)
json.dump(sel, open(os.path.join(out, "human", "SELECT.json"), "w")); json.dump({"human": 10}, open(os.path.join(out, "GROUPS.json"), "w"))
json.dump({}, open(meta, "w")); print(f"mix[bal]: エピソード {len(sel)} → {out}")
