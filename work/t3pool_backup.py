#!/usr/bin/env python3
"""11/02 box で作った T3 の手本プールを HF(katsukiono/parc2026-box の t3pools/)へ退避する(ユーザーの指示)。

品質の点検は Mac の d6m・d7m と同じ: 前・手首のどちらかに画素平均 2 未満のコマがある本は上げない(黒い一覧を <プール>_black.txt に書く)。
★ プールの中のファイルは動かさない(r3t3m2 の配合が symlink で読んでいる)。上げるのは /work/hfstage/<プール> に張った symlink。
上げた後に HF と手元の本数を照合する。トークンは ~/hf_token_main.txt(表示しない)。
usage: python t3pool_backup.py <プール dir> ...   (STEP=3: 何コマおきに見るか)
"""
import glob
import os
import sys

import cv2
import numpy as np

STEP = int(os.environ.get("STEP", "3"))
REPO = os.environ.get("REPO", "katsukiono/parc2026-box")


def frames(buf):
    b = bytes(np.asarray(buf, np.uint8)); i = 0; out = []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def black(f):
    z = np.load(f, allow_pickle=True)
    for cam in ("front_0", "wrist_0"):
        if cam not in z.files:
            continue
        fr = frames(z[cam])
        for j in range(0, len(fr), STEP):
            im = cv2.imdecode(np.frombuffer(fr[j], np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None or float(im.mean()) < 2:
                return True
    return False


def main():
    from huggingface_hub import HfApi
    api = HfApi(token=open(os.path.expanduser("~/hf_token_main.txt")).read().strip())
    for d in sys.argv[1:]:
        d = d.rstrip("/"); pn = os.path.basename(d)
        fs = sorted(glob.glob(d + "/*.npz"))
        bad = [os.path.basename(f) for f in fs if black(f)]
        open(f"{d}_black.txt", "w").write("".join(b + "\n" for b in bad))
        st = f"/work/hfstage/{pn}"; os.makedirs(st, exist_ok=True)
        for f in fs:
            if os.path.basename(f) not in bad and not os.path.exists(f"{st}/{os.path.basename(f)}"):
                os.symlink(os.path.abspath(f), f"{st}/{os.path.basename(f)}")
        n_up = len(fs) - len(bad)
        print(f"{pn}: {len(fs)} 本・黒いコマ {len(bad)} → {n_up} 本を上げる", flush=True)
        if not n_up:
            continue
        api.upload_folder(folder_path=st, path_in_repo=f"t3pools/{pn}", repo_id=REPO, repo_type="dataset", allow_patterns=["*.npz"],
                          commit_message=f"add t3pools/{pn}(box の T3 手本、黒いコマの本は除く)")
        hf = {f.path.split("/")[-1] for f in api.list_repo_tree(REPO, path_in_repo=f"t3pools/{pn}", repo_type="dataset") if f.path.endswith(".npz")}
        loc = set(os.listdir(st))
        print(f"  {pn}: HF {len(hf)} / 手元 {len(loc)} {'OK' if hf == loc else '★ 不一致'}", flush=True)
    print("T3POOL_BACKUP_DONE")


if __name__ == "__main__":
    main()
