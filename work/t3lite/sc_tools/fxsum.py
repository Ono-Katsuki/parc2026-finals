import json, collections, sys
for f in sys.argv[1:]:
    R = collections.defaultdict(list)
    for l in open(f, encoding="utf-8", errors="ignore"):
        if l.startswith("{"): r = json.loads(l.split(" | ")[0]); R[r["task"][2:].replace("KITCHEN_SCENE", "KS")[:26]].append(r)
    al = [r for v in R.values() for r in v]
    print(f.split("/")[-1], f"成功 {sum(r['success'] for r in al)}/{len(al)} done {sum(r['done'] for r in al)} 衝突 {sum(r['collided'] for r in al)} step中央 {sorted(r['steps'] for r in al)[len(al)//2] if al else 0}", "|", " ".join(f"{k}:{sum(r['success'] for r in v)}/{len(v)}" for k, v in R.items()))
