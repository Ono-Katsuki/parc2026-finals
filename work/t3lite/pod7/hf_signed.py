#!/usr/bin/env python3
"""★ 11/21 HF の私設リポの 1 ファイルの、期限つきの取得用 URL(署名つき・そのファイルだけ・短時間で切れる)を標準出力に 1 行で出す。
   Pod に HF のトークンを置かずにファイルを渡すため(hf_relay.sh)。呼ぶ側は画面・ログに出さないこと。トークンは出さない。
   usage: hf_signed.py <datasets のリポ 例 katsukiono/parc2026-box> <トークンの名前 例 main> <repo 内パス>"""
import sys
from pathlib import Path
from urllib.parse import urlparse
import requests
tok = Path(f"~/.hf_token_{sys.argv[2]}").expanduser().read_text().strip()
u = f"https://huggingface.co/datasets/{sys.argv[1]}/resolve/main/{sys.argv[3]}"; st = None
for _ in range(4):
    r = requests.head(u, headers={"Authorization": f"Bearer {tok}"}, allow_redirects=False, timeout=30); st = r.status_code
    loc = r.headers.get("Location")
    if st not in (301, 302, 303, 307, 308) or not loc: break
    if loc.startswith("/"): u = "https://huggingface.co" + loc; continue
    if urlparse(loc).netloc.endswith("huggingface.co"): u = loc; continue   # まだ HF の中 → トークンつきでもう 1 段
    print(loc); sys.exit(0)                                                # 外の配信元 = 署名つき
sys.stderr.write(f"署名つき URL が取れない(status {st})\n"); sys.exit(1)
