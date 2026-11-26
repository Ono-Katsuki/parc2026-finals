import json, sys, numpy as np
A = {r["f"]: r for r in json.load(open(sys.argv[1])) if r["d"] == "c7_ho"}; B = json.load(open(sys.argv[2]))
same = sum(A[r["f"]]["ans"] == r["ans"] for r in B); da = [abs(A[r["f"]]["a"] - r["a"]) for r in B]; print("同じ答え", same, "/", len(B), "掴む誤差の差 中央", np.median(da), "最大", max(da), "1cm 超", sum(d > 1 for d in da))
S = [A[r["f"]] for r in B]; print("同じ 100 枚: 遅い経路 掴む 中央", np.median([r["a"] for r in S]), "置く", np.median([r["b"] for r in S if r["b"] is not None]), "| 速い経路 掴む", np.median([r["a"] for r in B]), "置く", np.median([r["b"] for r in B if r["b"] is not None]))
for r in B:
    if A[r["f"]]["ans"] != r["ans"]: print(" ", A[r["f"]]["ans"][:90], "|", r["ans"][:90]); break
