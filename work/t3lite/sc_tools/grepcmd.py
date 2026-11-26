import json, sys
p = sys.argv[1]; pats = sys.argv[2:]
out = []
for l in open(p, errors="replace"):
    if not any(x in l for x in pats): continue
    try: d = json.loads(l)
    except Exception: continue
    m = d.get("message", {})
    if not isinstance(m, dict): continue
    c = m.get("content")
    if not isinstance(c, list): continue
    for b in c:
        if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash":
            cmd = b["input"].get("command", "")
            if any(x in cmd for x in pats): out.append((d.get("timestamp", ""), cmd))
for t, c in out[-8:]: print("=====", t); print(c[:2500])
