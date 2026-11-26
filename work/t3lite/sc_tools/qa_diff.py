import csv, sys
a = list(csv.reader(open(sys.argv[1], encoding="utf-8", newline=""))); b = list(csv.reader(open(sys.argv[2], encoding="utf-8", newline="")))
print("行数", len(a), len(b)); n = 0
for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
        n += 1
        for j, (p, q) in enumerate(zip(x, y)):
            if p != q: print(f"行 {i} 列 {j} No.{x[1] if len(x) > 1 else '?'}: 前 [{p[:300]}] → 今 [{q[:300]}]")
print("違う行", n)
