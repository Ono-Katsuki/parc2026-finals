#!/usr/bin/env python3
"""再起動で消えた作業用の置き場(scratchpad)の道具を、セッションの記録(jsonl)の Write / Edit から作り直す。usage: recover.py <jsonl> <出力先>"""
import json, sys, os
src, out = sys.argv[1:3]; F = {}; n = 0
for line in open(src, errors="replace"):
    if '"tool_use"' not in line: continue
    try: j = json.loads(line)
    except Exception: continue
    c = (j.get("message") or {}).get("content")
    if not isinstance(c, list): continue
    for b in c:
        if not isinstance(b, dict) or b.get("type") != "tool_use": continue
        i = b.get("input") or {}; p = i.get("file_path", "")
        if "/scratchpad/" not in p: continue
        k = p.split("/scratchpad/", 1)[1]
        if b.get("name") == "Write": F[k] = i.get("content", "")
        elif b.get("name") == "Edit" and k in F:
            o, nw = i.get("old_string", ""), i.get("new_string", "")
            if o in F[k]: F[k] = F[k].replace(o, nw) if i.get("replace_all") else F[k].replace(o, nw, 1)
            else: n += 1
for k, v in F.items():
    d = os.path.join(out, k); os.makedirs(os.path.dirname(d), exist_ok=True); open(d, "w").write(v)
print("書き戻した", len(F), "本 / 当たらなかった Edit", n); print(" ".join(sorted(F)))
