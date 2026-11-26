import torch, sys
A = torch.load(sys.argv[1], weights_only=False, map_location="cpu"); B = torch.load(sys.argv[2], weights_only=False, map_location="cpu")
print("キー A", sorted(A.keys())); print("キー B", sorted(B.keys()))
for k in sorted(set(A) | set(B)):
    a, b = A.get(k), B.get(k)
    if isinstance(a, dict) and isinstance(b, dict):
        same = all((k2 in b) and torch.equal(a[k2], b[k2]) for k2 in a) and set(a) == set(b); print(f"  {k}: {'同じ' if same else '違う'}(テンソル {len(a)} / {len(b)})")
    elif torch.is_tensor(a) and torch.is_tensor(b): print(f"  {k}: {'同じ' if torch.equal(a, b) else '違う'}")
    else: print(f"  {k}: A={'無' if a is None else (a if not isinstance(a, dict) else 'dict')} B={'無' if b is None else (b if not isinstance(b, dict) else 'dict')}"[:200])
