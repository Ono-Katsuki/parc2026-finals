import csv, sys, re
rows = list(csv.reader(open(sys.argv[1], encoding="utf-8")))
mode = sys.argv[2]; out = []
for r in rows[4:]:
    if len(r) < 10 or not r[1].strip().isdigit(): continue
    n = int(r[1]); q, a, st = r[5], r[6], r[9]
    if mode == "tail":
        if n >= int(sys.argv[3]): out.append((n, st, q, a))
    elif mode == "grep":
        if re.search(sys.argv[3], q + a): out.append((n, st, q, a))
print("件数", len([r for r in rows[4:] if len(r) > 1 and r[1].strip().isdigit()]))
for n, st, q, a in out:
    L = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    print(f"--- No.{n} [{st}]\nQ: {q[:L]}\nA: {a[:L]}")
