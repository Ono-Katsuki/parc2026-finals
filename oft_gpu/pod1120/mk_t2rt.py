#!/usr/bin/env python3
"""run_t1rt.sh → run_t2rt.sh(置き換えは 1 つずつ数を確かめる)"""
import sys
src, dst = sys.argv[1:3]
s = open(src).read()

def rep(a, b, n=1):
    global s
    c = s.count(a)
    assert (c >= 1 if n is None else c == n), (a[:60], c, n)
    if n is None: print("  置き換え", c, "箇所:", a[:50])
    s = s.replace(a, b)

# 見出し
rep("""# ★ 11/20 Pod: T1 の「作り直した手本」レグ(r3t1rt)。ユーザーの指示。setup.sh(11/03 のキット)の後に打つ。
#   印は $P/stamps_rt に付け、もう一度打てば済んだ段を飛ばす。記録 records/2026-10-30/r3x.md の 11/20 夜。
#   前提(Mac から置く): $P/rt_t1/{src/*.npz,replay.json,tasks.txt,orig.json}(rt_smooth.py export の束)・$P/r3t1m_memE.txt(400 行)・~/r3x/pod1120/(この dir)
#   1) 材料: r3t1ms 14k の zip(73f0344e)→ /work/r3t1ms_c14000/policy → HF の expert_14000(r3t1ms4p)を当てて 今の候補 $CAND(全テンソルの digest を照合)・dgte_t1sm4(2,127)
#   2) 束を EGL で開ループ再生して画像を撮り直す → 再生の out を HF へ退避 → 3) 差し替えた選び出し dgte_t1rt(rt_assemble.py。外れた本は元のまま)
#      → 配合(11/03 と同じ引数・倍率 K=3)→ 元の配合(kit/ref)と照合(名前を dgte_t1sm4 に戻して全 JSON と本数の行が一致)
#   4) 20 step のベンチ(POD_BENCH_ONLY=1 ならここで終わる)→ 5) 学習 14k(ckpt 7k)今の候補から・lr 1.25e-5・expert 面・batch 8
#      学習の間に: 今の候補の memG → 7k が出たら 7k の memG
#   6) expert(7k・14k)を HF へ → 7) 14k の memG → 対の比べ(pair_compare.py)+ 項(rt_terms.py)→ 結果を HF へ""",
"""# ★ 11/21 Pod: T2 の「作り直した手本」レグ(r3t2rt)。run_t1rt.sh(11/20・T1)の写しを T2 用に書き換えたもの(作り方は同じ dir の mk_t2rt.py。T1 の台本は触らない)。setup.sh(11/03 のキット)の後に打つ。
#   印は $P/stamps_rt2 に付け、もう一度打てば済んだ段を飛ばす。記録 records/2026-10-30/r3x.md の 11/20 夜〜11/21。
#   前提(Mac から置く): $P/rt_t2/{src/*.npz,replay.json,tasks.txt,orig.json}(RT_SET=t2 rt_smooth.py export の束)・$P/r3t2m_memE.txt(= work/t2eval/r3t2m3_memE.txt・400 行。無ければキットから写す)・~/r3x/pod1120/(この dir)
#   1) 材料: r3t2m4 41k の zip(4e83c9ee)→ 今の候補 $CAND(zip の重みそのまま)・dgte_t2sm2(5,713)・元の配合の記録(HF data/r3t2m4 の BOOST・MIX.md → /work/ref_t2)
#   2) 束を EGL で開ループ再生して画像を撮り直す → 再生の out を HF へ退避 → 3) 差し替えた選び出し dgte_t2rt(rt_assemble.py。外れた本は元のまま)
#      → 配合(r3t2m4 と同じ引数・倍率 K=8)→ 元の配合の記録と照合(名前を dgte_t2sm2 に戻して BOOST.json と MIX.md の本数の行が一致。GROUPS・SELECT は記録が無いので比べない = RT_MIXCHECK_SUBSET=1)
#   4) 20 step のベンチ(POD_BENCH_ONLY=1 ならここで終わる)→ 5) 学習 POD_STEPS(既定 14k・ckpt 半分)今の候補から・lr 1.03e-5(r3t2m4・r3t2m5 と同じ山)・expert 面・batch 8
#      学習の間に: 今の候補の memG → 半分が出たら その memG
#   6) expert(半分・最終)を HF へ → 7) 最終の memG → 対の比べ(pair_compare.py)+ 項(rt_terms.py)→ 結果を HF へ""")
rep("#   usage: setsid nohup bash ~/r3x/pod1120/run_t1rt.sh >> ~/data/parc/pod_rt.log 2>&1 < /dev/null &",
    "#   usage: setsid nohup bash ~/r3x/pod1120/run_t2rt.sh >> ~/data/parc/pod_rt2.log 2>&1 < /dev/null &")
rep("ST=$P/stamps_rt;", "ST=$P/stamps_rt2;")
rep("TAG=r3t1rt; CTAG=r3t1ms4c14000; CAND=/work/r3t1ms4_c14000/policy; B=$P/rt_t1; TF=$P/r3t1m_memE.txt; RES=$P/results",
    "TAG=r3t2rt; CTAG=r3t2m4c41000; CAND=/work/r3t2m4_c41000/policy; B=$P/rt_t2; TF=$P/r3t2m_memE.txt; RES=$P/results; REF=/work/ref_t2\nT2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'")
rep("SRC0=$P/r3gen/dgte_t1sm4; SRC1=$P/r3gen/dgte_t1rt; OUTR=$P/r3gen/rt_t1_out;", "SRC0=$P/r3gen/dgte_t2sm2; SRC1=$P/r3gen/dgte_t2rt; OUTR=$P/r3gen/rt_t2_out;")
rep('say() { echo "$(date -u \'+%m/%d %H:%M:%S\') pod_rt[', 'say() { echo "$(date -u \'+%m/%d %H:%M:%S\') pod_rt2[')
# 1) 材料
a = s.index("  if [ ! -f /work/r3t1ms_c14000/policy/model.safetensors ]; then")
b = s.index("  : > /work/holdout_none.txt")
s = s[:a] + """  [ -s $TF ] || cp $K/work/t2eval/r3t2m3_memE.txt $TF
  if [ ! -f $CAND/model.safetensors ]; then
    z=$(hfget HF_MODELS_USER/parc2026-models models pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip) || { say "★ r3t2m4 41k の zip を取れない"; exit 1; }
    [ "$(sha8 "$z")" = 4e83c9ee ] || { say "★ zip の sha256 が 4e83c9ee でない"; exit 1; }
    policy_from_zip "$z" $CAND || { say "★ zip の展開"; exit 1; }
    rm -f "$z"
  fi
  if [ "$(ls $SRC0 2>/dev/null | grep -c 'npz$')" != 5713 ]; then
    t=$(hfget HF_MODELS_USER/parc2026-models models data/r3t2m4/dgte_t2sm2.tar) || { say "★ dgte_t2sm2.tar を取れない"; exit 1; }
    tar -xf "$t" -C $P/r3gen && rm -f "$t"
    [ "$(ls $SRC0 | grep -c 'npz$')" = 5713 ] || { say "★ dgte_t2sm2 が 5713 本でない"; exit 1; }
  fi
  if [ ! -s $REF/BOOST.json ] || [ ! -s $REF/MIX.md ]; then   # 元の配合の記録(11/02 に box から HF へ上げたもの)
    mkdir -p $REF
    f=$(hfget HF_MODELS_USER/parc2026-models models data/r3t2m4/BOOST_r3t2m4.json) && cp "$f" $REF/BOOST.json
    f=$(hfget HF_MODELS_USER/parc2026-models models data/r3t2m4/MIX_r3t2m4.md) && cp "$f" $REF/MIX.md
    [ -s $REF/BOOST.json ] && [ -s $REF/MIX.md ] || { say "★ 元の配合の記録を取れない"; exit 1; }
  fi
""" + s[b:]
rep('[ "$(grep -c . $TF)" = 400 ] || { say "★ 物差し $TF が 400 行でない"; exit 1; }\n', "")
rep("  : > /work/holdout_none.txt\n", "  : > /work/holdout_none.txt\n  [ \"$(grep -c . $TF)\" = 400 ] || { say \"★ 物差し $TF が 400 行でない\"; exit 1; }\n")
rep("""  say "   今の候補 $(sha8 $CAND/model.safetensors)(期待 d9e60177)・dgte_t1sm4 $(ls $SRC0 | wc -l)・束 $(grep -c . $B/tasks.txt) 本"
  [ "$(sha8 $CAND/model.safetensors)" = d9e60177 ] || say "(sha256 は保存のし方で変わりうる。全テンソルの digest は rebuild_from_expert.py が照合済み)"
""", """  say "   今の候補 $(sha8 $CAND/model.safetensors)(zip 4e83c9ee の重みそのまま)・dgte_t2sm2 $(ls $SRC0 | wc -l)・束 $(grep -c . $B/tasks.txt) 本"
""")
# 2) 再生
rep("W=/work/rt_t1_w;", "W=/work/rt_t2_w;")
rep("PARC_MODEL_ID=transplant_t1rt", "PARC_MODEL_ID=transplant_t2rt")
rep("/work/rt_t1_out.tar", "/work/rt_t2_out.tar", None)
rep("tar -cf /work/rt_t2_out.tar rt_t1_out )", "tar -cf /work/rt_t2_out.tar rt_t2_out )")
rep("$HFD/rt_t1_out.tar", "$HFD/rt_t2_out.tar")
# 3) 配合
rep("rt_assemble_t1", "rt_assemble_t2", None)
rep('--cats "Background Textures,Light Conditions"', '--cats "$T2CATS"')
rep("/work/pi/jerk_cache_t1rt.json", "/work/pi/jerk_cache_t2rt.json")
rep("$PY $K/oft_gpu/boost_select.py $MIX 3 >>", "$PY $K/oft_gpu/boost_select.py $MIX 8 >>")
rep("  # 元の配合(kit/ref = r3t1ms4)と照合: 名前の dgte_t1rt を dgte_t1sm4 に戻すと、全部の JSON(BOOST・GROUPS・各群の SELECT = 倍率)と MIX.md の本数の行(jerk の節より前)が一致すること",
    "  # 元の配合の記録(HF data/r3t2m4)と照合: 名前の dgte_t2rt を dgte_t2sm2 に戻すと、BOOST.json(倍率・作り手ごとの本数)と MIX.md の本数の行(jerk の節より前)が一致すること")
rep("  if $PY $H/rt_mixcheck.py $MIX $K/ref\n", "  if RT_MIXCHECK_SUBSET=1 $PY $H/rt_mixcheck.py $MIX $REF\n")
rep("配合は元(r3t1ms4)と同じ顔ぶれ・同じ倍率", "配合は元(r3t2m4)と同じ本数・同じ倍率")
# 5) 学習
rep("--lr 1.25e-5 --surface expert", "--lr ${POD_LR:-1.03e-5} --surface expert")
rep("${CTAG}_t1", "${CTAG}_t2", None)
rep("${TAG}c${HALF}_t1", "${TAG}c${HALF}_t2", None)
rep("${TAG}c${STEPS}_t1", "${TAG}c${STEPS}_t2", None)
rep("${TAG}c${n}_t1", "${TAG}c${n}_t2", None)
# 7) 参考と成果
rep("""if [ ! -d $RES/memg_r3t1ms4c14000_t1_1104 ]; then   # 参考: 11/04 の Pod で測った同じモデルの memG(機械の違いだけの揺れを見る)
  t=$(hfget HF_MODELS_USER/parc2026-models models data/pod1103/pod_memg_t1.tar 2>/dev/null) && mkdir -p /work/old1104 && tar -xf "$t" -C /work/old1104 && [ -d /work/old1104/memg_r3t1ms4c14000_t1 ] && mv /work/old1104/memg_r3t1ms4c14000_t1 $RES/memg_r3t1ms4c14000_t1_1104
fi""", """if [ ! -d $RES/memg_r3t2m4c41000_1104 ]; then   # 参考: 11/04 の Pod で測った同じモデルの memG(機械の違いだけの揺れを見る)
  t=$(hfget HF_MODELS_USER/parc2026-models models data/pod1103/pod_memg_t2.tar 2>/dev/null) && mkdir -p /work/old1104 && tar -xf "$t" -C /work/old1104 && [ -d /work/old1104/memg_r3t2m4c41000 ] && mv /work/old1104/memg_r3t2m4c41000 $RES/memg_r3t2m4c41000_1104
fi""")
rep("memg_r3t1ms4c14000_t1_1104", "memg_r3t2m4c41000_1104", None)
rep('echo "== Pod T1 memG:', 'echo "== Pod T2 memG:')
rep("$P/pod_compare_rt.txt", "$P/pod_compare_rt2.txt", None)
rep("/work/pod_memg_rt_t1.tar", "/work/pod_memg_rt_t2.tar", None)
rep("$HFD/pod_memg_rt_t1.tar", "$HFD/pod_memg_rt_t2.tar")
rep("$HFD/pod_compare_rt_t1.txt", "$HFD/pod_compare_rt_t2.txt")
rep("cp $P/pod_rt.log $P/pod_memg.log", "cp $P/pod_rt2.log $P/pod_memg.log")
rep("hfput /work/rt_logs $HFD/logs_t1", "hfput /work/rt_logs $HFD/logs_t2")
rep("mkdir -p /work/rt_logs &&", "rm -rf /work/rt_logs; mkdir -p /work/rt_logs &&")
rep('pod_stop "T1 のレグが終わって成果を確かめた"', 'pod_stop "T2 のレグが終わって成果を確かめた"')
rep("say \"POD_RT_DONE(", "say \"POD_RT2_DONE(")
rep("★ POD_RT_INCOMPLETE", "★ POD_RT2_INCOMPLETE")
left = [l for l in s.splitlines() if "t1" in l.replace("t1csv", "").replace("run_t1rt.sh(11/20・T1)", "") or "T1" in l.replace("T1 の台本は触らない", "").replace("PARC_T1_TASKS_CSV", "").replace("・T1)", "")]
print("t1/T1 が残る行:", len(left))
for l in left: print("  ", l[:200])
open(dst, "w").write(s)
