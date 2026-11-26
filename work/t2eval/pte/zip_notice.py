#!/usr/bin/env python3
"""★ 11/21 提出 zip の権利の表記だけを差し替える・足す(9GB を書き直さない。swap_server.py と同じやり方 = 新しい版を末尾に足し、中央ディレクトリから古い版を外す)。
   表記の本文は oft_gpu/licenses_r3/<pi|t3>/(Gemma の規約・Apache-2.0 は公開の本文をそのまま置いたもの)。
     pi(T1・T2 = π₀.₅ を追加学習した重み + PaliGemma のトークナイザ + vendor/lerobot):
       THIRD_PARTY_LICENSES.md(OFT 期の雛形が入っている → 差し替え)・NOTICE・GEMMA_TERMS_OF_USE.md・GEMMA_PROHIBITED_USE_POLICY.md・vendor/lerobot/LICENSE
     t3(Qwen3.5-0.8B の追加学習 3 本 + DINOv2-small):
       THIRD_PARTY_LICENSES.md・LICENSE-Apache-2.0.txt
   重み・サーバ・requirements.txt には触らない(前後で、表記のほかの全メンバーの CRC と大きさが同じことを確かめる)。zip の sha256 は変わる → レポートのハッシュはこの後で取る。
   usage: zip_notice.py <zip> <pi|t3> [--dry]   印 ZIP_NOTICE_DONE"""
import sys, zipfile
from pathlib import Path

L = Path(__file__).resolve().parents[3] / "oft_gpu" / "licenses_r3"
SETS = {
    "pi": {"THIRD_PARTY_LICENSES.md": "pi/THIRD_PARTY_LICENSES.md", "NOTICE": "pi/NOTICE", "GEMMA_TERMS_OF_USE.md": "pi/GEMMA_TERMS_OF_USE.md",
           "GEMMA_PROHIBITED_USE_POLICY.md": "pi/GEMMA_PROHIBITED_USE_POLICY.md", "vendor/lerobot/LICENSE": "pi/LICENSE-lerobot.txt"},
    "t3": {"THIRD_PARTY_LICENSES.md": "t3/THIRD_PARTY_LICENSES.md", "LICENSE-Apache-2.0.txt": "t3/LICENSE-Apache-2.0.txt"},
}
NEED = {"pi": ("model_weights/policy/model.safetensors", "vendor/lerobot/__init__.py"), "t3": ("model_weights/qwen/model.safetensors", "model_weights/dinov2/model.safetensors")}


def main():
    zp, kind = sys.argv[1], sys.argv[2]; new = {k: (L / v).read_bytes() for k, v in SETS[kind].items()}
    assert b"Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms" in new.get("NOTICE", b"Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms")
    with zipfile.ZipFile(zp) as z:
        names = z.namelist(); before = {i.filename: (i.CRC, i.file_size) for i in z.infolist()}
        assert "policy_server.py" in names, "policy_server.py が直下に無い(フォルダごと固めた zip は対象外)"
        for n in NEED[kind]: assert n in names, f"★ この zip は {kind} の形ではない({n} が無い)"
        if kind == "t3": assert all(f"model_weights/{q}/model.safetensors" in names for q in ("qwen", "qwen_place", "qwen_fx")) and not any(n.startswith("model_weights/qwen_req/") for n in names), "★ Qwen の本数が表記(qwen・qwen_place・qwen_fx の 3 本)と違う → 表記を直してから"
        old = {k: (z.read(k) if k in names else None) for k in new}
    for k in new: print(f"  {k}: {'足す' if old[k] is None else '同じ(触らない)' if old[k] == new[k] else '差し替え'}({len(new[k])} B)")
    if "--dry" in sys.argv: print("ZIP_NOTICE_DRY"); return
    with zipfile.ZipFile(zp, "a", compression=zipfile.ZIP_DEFLATED) as z:
        for k, b in new.items():
            if old[k] == b: continue
            if old[k] is not None: i = z.getinfo(k); z.filelist.remove(i); del z.NameToInfo[k]
            z.writestr(k, b)
    with zipfile.ZipFile(zp) as z:
        after = {i.filename: (i.CRC, i.file_size) for i in z.infolist()}; ns = [i.filename for i in z.infolist()]
        assert len(ns) == len(set(ns)), "同じ名前が 2 つある"
        for k, b in new.items(): assert z.read(k) == b
        other = [k for k in before if k not in new]; assert all(after.get(k) == before[k] for k in other) and set(after) == set(before) | set(new), "表記のほかのメンバーが変わった"
        print(f"  表記のほかの {len(other)} メンバーは CRC・大きさとも同じ  全 {len(ns)} 本")
    print("ZIP_NOTICE_DONE")


if __name__ == "__main__":
    main()
