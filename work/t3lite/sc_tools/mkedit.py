import sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("case $V in kzp|kza|kzn|kzan|kzg|kzga|kzs15|kzs10) ;; *)", "case $V in kzp|kza|kzn|kzan|kzg|kzga|kzs15|kzs10|kzd) ;; *)")
rep("並進の指令の立ち上がりの上限 0.15 / 0.10(sl_patch.py)\n", "並進の指令の立ち上がりの上限 0.15 / 0.10(sl_patch.py)・kzd = kzp + 学んだ「終わり」で聞き直し(dg_patch.py の門 + head_d5D.pt + qwen_req)\n")
rep("  ./venv/bin/python $P/sub_strip.py", "  case $V in kzd) ./venv/bin/python $P/dg_patch.py $S/ps_meas.py || exit 1 ;; esac\n  ./venv/bin/python $P/sub_strip.py")
rep("    [ -e $B/model_weights/$f ] || { echo \"★ 重みが無い $f\"; exit 1; }; ln -s ${$(echo $B/model_weights/$f):A} $S/model_weights/$f; done\n",
    "    src=$B/model_weights/$f; [ $V = kzd ] && [ $f = head.pt ] && src=work/t3lite/fxh/head_d5D.pt   # kzd の頭: 行動を出す net は head_d3 と同一・終わりの枝と門だけ違う\n"
    "    [ -e $src ] || { echo \"★ 重みが無い $f\"; exit 1; }; ln -s ${$(echo $src):A} $S/model_weights/$f; done\n"
    "  case $V in kzd) [ -d $B/model_weights/qwen_req/ ] || { echo \"★ qwen_req が無い\"; exit 1; }; ln -s ${$(echo $B/model_weights/qwen_req):A} $S/model_weights/qwen_req ;; esac\n")
rep("  case $V in kzp|kza|kzg|kzga|kzs15|kzs10) for f in yc_book.pt", "  case $V in kzp|kza|kzg|kzga|kzs15|kzs10|kzd) for f in yc_book.pt")
rep('[ -e $S/model_weights/qwen_req ] && { echo "★ qwen_req が入っている"; exit 1; }\n',
    'case $V in kzd) [ -e $S/model_weights/qwen_req/model.safetensors ] || { echo "★ qwen_req が無い"; exit 1; }; grep -q "self.dgate(hh)" $S/policy_server.py || { echo "★ 終わりの門が無い"; exit 1; }\n'
    '    [ "$(md5 -q $S/model_weights/head.pt)" = ba225a892f1f5cafa538afc1c5e19d75 ] || { echo "★ 頭が head_d5D でない"; exit 1; } ;;\n'
    '  *) [ -e $S/model_weights/qwen_req ] && { echo "★ qwen_req が入っている"; exit 1; }; grep -q "dgate" $S/policy_server.py && { echo "★ 終わりの門が入っている"; exit 1; } ;; esac\n')
open(p, "w").write(s); print("ok")
