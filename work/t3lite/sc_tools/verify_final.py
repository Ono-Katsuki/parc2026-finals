#!/usr/bin/env python3
"""★ 11/24 最終提出の確認(読むだけ)。T3 の zip を、記録の表・前の版 mfwhr の表・手元の重み・HF の写しと照らし、T1/T2 は記録の表・サーバの sha・git の変更の有無を見る。usage: verify_final.py"""
import difflib, hashlib, os, re, subprocess, sys, zipfile
R = os.path.expanduser("~/dev/PARC2026_pre"); H = R + "/records/2026-11-20/final_hashes/"; ng = 0
def ck(ok, t):
    global ng; ng += not ok; print(("  OK " if ok else "★ NG ") + t)
def table(f):
    L = open(H + f).read().splitlines(); return L[1].split()[-1], {l.split(None, 2)[2]: (l.split()[0], int(l.split()[1])) for l in L[2:]}
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as r:
        for b in iter(lambda: r.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
Z = R + "/work/t3sub_kzs15fdcgymfwhrts.zip"; D = R + "/work/t3sub_kzs15fdcgymfwhrts"
zs, new = table("t3sub_kzs15fdcgymfwhrts.zip.sha256.txt"); _, old = table("t3sub_kzs15fdcgymfwhrs.zip.sha256.txt")
print("T3"); ck(sha(Z) == zs == "04e34c8e69dd77e721ff844b12fae40fadf2042ca25dbcc2ee4950a28e9c18a0", "手元の zip の sha = 記録 = 提出時に出した値")
with zipfile.ZipFile(Z) as f:
    ck(f.testzip() is None, "zip の CRC"); got = {}
    for i in f.infolist():
        if i.is_dir(): continue
        h = hashlib.sha256()
        with f.open(i) as r:
            for b in iter(lambda: r.read(1 << 22), b""): h.update(b)
        got[i.filename] = (h.hexdigest(), i.file_size)
    sv = f.read("policy_server.py").decode()
ck(got == new, f"zip の中身 {len(got)} 個 = 記録の表")
df = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k)); ck(df == ["policy_server.py"], f"前の版 mfwhr との差は policy_server.py だけ: {df}")
prev = open(R + "/work/t3sub_kzs15fdcgymfwhrs/policy_server.py").read(); ck(hashlib.sha256(prev.encode()).hexdigest() == old["policy_server.py"][0], "比べる mfwhr のサーバ = 前回提出の sha")
d = [l for l in difflib.unified_diff(prev.splitlines(), sv.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
print("     サーバの差の行:"); [print("      ", l[:150]) for l in d]
ck(len(d) == 8 and all("FutureTimeout" in l or "timeout=" in l or "_sv" in l or "get_action(obs)" in l or "__dict__" in l or "return _y" in l for l in d), f"差は {len(d)} 行で、時間切れの枝だけ")
ck(not re.search(r"T3_DBG|T3_XLOG|timeout=170|/Users/|/root/", sv), "測定用の行・手元のパスが無い"); compile(sv, "s", "exec"); ck(True, "サーバの文法")
ck(all(sha(os.path.realpath(D + "/" + k)) == v[0] for k, v in new.items() if k.startswith("model_weights/") and v[1] < 3e7), "小さい重みの手元の実体 = zip")
big = {k: v for k, v in new.items() if v[1] >= 3e7}; ck(all(sha(os.path.realpath(D + "/" + k)) == v[0] for k, v in big.items()), f"大きい重み {len(big)} 個の手元の実体 = zip")
print("HF の写し")
try:
    from huggingface_hub import HfApi
    api = HfApi(token=open(os.path.expanduser("~/.hf_token_main")).read().strip()); e = api.get_paths_info("katsukiono/parc2026-box", ["final/t3/t3sub_kzs15fdcgymfwhrts.zip"], repo_type="dataset")[0]
    ck(e.lfs.sha256 == zs and e.size == os.path.getsize(Z), "HF の sha と大きさ = 手元")
except Exception as ex: ck(False, f"HF {type(ex).__name__}")
print("T1 / T2(最終フォーム 1134・1135 は 11/23 のまま)")
for t, f, z, w in (("T1", "sub_t1_r3t1rtc14000_te10.zip.sha256.txt", "2c4a33fb808719e04b08fd890982763f12e11d91fce145eeb6ecc21005ff4a59", "606835936a06aafae80e88bea29a798fdbd5e54369ba73c6c819744a12ba6d98"), ("T2", "sub_t2_r3t2m4c41000_te10.zip.sha256.txt", "d42cf4a5fe454a345fc66eb63b2838d5ddd83e253e43c1c4d89457ef99e73a30", "38bbadd31b3f37ccfc7a4d5d41f16f365f044de61d75ab377d5d565fb2973917")):
    a, b = table(f); ck(a == z and b["model_weights/policy/model.safetensors"][0] == w, f"{t} の記録の表 = レポートに書いた zip と重みの sha"); ck(b["policy_server.py"][0] == sha(R + "/work/t2eval/pte/srv_sub/policy_server.py"), f"{t} のサーバ srv_sub = 提出時の表(未変更)")
g = subprocess.run(["git", "-C", R, "log", "--since=2026-11-24 00:00", "--format=%h %s", "--", "work/t2eval/pte/srv_sub", "records/2026-11-20/final_hashes/sub_t1_r3t1rtc14000_te10.zip.sha256.txt", "records/2026-11-20/final_hashes/sub_t2_r3t2m4c41000_te10.zip.sha256.txt"], capture_output=True, text=True).stdout.strip()
ck(g == "", "T1/T2 のサーバと表に、今日のコミットなし" + (f": {g}" if g else "")); st = subprocess.run(["git", "-C", R, "status", "--porcelain", "--", "work/t2eval/pte/srv_sub/policy_server.py", "records/2026-11-20/final_hashes"], capture_output=True, text=True).stdout.strip(); ck(st == "", "最終の表に未コミットの変更なし" + (f": {st}" if st else ""))
print("レポート"); rp = open(R + "/records/2026-11-24/report/report.html").read(); ck(all(x in rp for x in (zs, "2c4a33fb808719e04b08fd890982763f12e11d91fce145eeb6ecc21005ff4a59", "d42cf4a5fe454a345fc66eb63b2838d5ddd83e253e43c1c4d89457ef99e73a30", "aabdeafe")), "レポートの 3 つの zip の sha と T3 のサーバ = 提出物")
print("VERIFY_DONE", "すべて一致" if not ng else f"★ {ng} 件の不一致"); sys.exit(bool(ng))
