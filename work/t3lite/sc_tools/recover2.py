#!/usr/bin/env python3
"""recover.py の続き: Bash の here-document(cat > $SC/名前 <<'印' … 印)で作った道具を書き戻す(同じ名前は最後のもの)。usage: recover2.py <jsonl> <出力先>"""
import json, sys, os, re
src, out = sys.argv[1:3]; F = {}
R = re.compile(r"cat\s*>\s*\"?(\$SC|\$\{SC\}|[^\s\"]*scratchpad)/([\w./-]+)\"?\s*<<-?\s*['\"]?(\w+)['\"]?\n(.*?)\n\3(?=\n|$)", re.S)
for line in open(src, errors="replace"):
    if '"Bash"' not in line: continue
    try: j = json.loads(line)
    except Exception: continue
    c = (j.get("message") or {}).get("content")
    if not isinstance(c, list): continue
    for b in c:
        if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash":
            for m in R.finditer((b.get("input") or {}).get("command", "")): F[m.group(2)] = m.group(4) + "\n"
for k, v in F.items():
    d = os.path.join(out, k); os.makedirs(os.path.dirname(d), exist_ok=True); open(d, "w").write(v)
print("書き戻した", len(F), "本"); print(" ".join(sorted(F)))
