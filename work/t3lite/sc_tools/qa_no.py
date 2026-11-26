import csv, sys
rows = list(csv.reader(open(sys.argv[1], encoding="utf-8"))); want = {int(x) for x in sys.argv[2].split(",")}; L = int(sys.argv[3]) if len(sys.argv) > 3 else 500
for r in rows[4:]:
    if len(r) < 10 or not r[1].strip().isdigit() or int(r[1]) not in want: continue
    print(f"--- No.{r[1]} [{r[9]}]\nQ: {r[5][:L]}\nA: {r[6][:L]}")
