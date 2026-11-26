# r2tsel2 の先生の手本一覧: もとの R1 の失敗が大づかみ型の手本(r2tsel と同じ 2,114 本)から、
# 「隙間の狭い基タスク」= 先生の手本のもとの半分超が数 mm 型の基タスク の手本を全部外す(評価の結果は使わない)
import glob, json, os, re, zipfile, collections, numpy as np
B = lambda t: re.sub(r"(_view_.*|_add_\d+.*|_moved_.*|_level\d+_sample\d+.*|_initstate_.*|_noise_.*|_light_.*|_table_\d+.*|_tb_\d+.*|_lan_.*|_language_.*)$", "", t)
def meta(f):
    with zipfile.ZipFile(f) as z: return json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
cls = json.load(open("work/teacher/teacher_src_class_mac.json"))
rows = []
for f in sorted(glob.glob("work/pool_teacher_sft/*.npz")):
    m = meta(f); c = cls.get("|".join(map(str, m["src"])), ["missing", None, B(m["task_id"])])
    rows.append((os.path.basename(f), B(m["task_id"]), c[0]))
by = collections.defaultdict(collections.Counter)
for _, b, c in rows: by[b][c] += 1
# ★ 10/07 押すタスク(皿をコンロの前へ)は外す: 判定の特徴(掴む step・深さ・持ち上げ)は掴むタスク用で、押すタスクでは粗い(記録 10/06)。
#   R1 の衝突はクリームチーズを中央 62mm 押す(3mm 未満 2%・1cm 未満 14%、objpos)= 経路の大づかみな失敗で、r2tsel 9k の t2col で 3→7 と伸びた
tight = sorted(b for b, c in by.items() if c["fine"] > 0.5 * sum(c.values()) and not b.startswith("push_"))
print("隙間の狭い基タスク(手本のもとの半分超が数 mm 型):")
for b in tight:
    c = by[b]; n = sum(c.values()); print(f"  数 mm {c['fine']}/{n} ({c['fine']/n:.0%})・大づかみ {c['coarse']}  {b}")
sel = [r for r in rows if r[2] == "coarse"]
sel2 = [r for r in sel if r[1] not in tight]
print(f"r2tsel(大づかみ型)= {len(sel)} 本 → r2tsel2 = {len(sel2)} 本(外す {len(sel) - len(sel2)} 本)")
for out_ in ("work/teacher/r2tsel2_files.txt", "work/evalcfg/r2tsel2_files.txt"):
    open(out_, "w").write("".join(r[0] + "\n" for r in sel2))
open("work/teacher/tight_bases.txt", "w").write("".join(b + "\n" for b in tight))
print("保存 work/teacher/r2tsel2_files.txt(= work/evalcfg/、kit に入る)/ work/teacher/tight_bases.txt")
