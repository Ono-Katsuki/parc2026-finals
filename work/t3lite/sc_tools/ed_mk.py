import sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
rep("case $V in kzp|kza|kzn|kzan|kzg|kzga) ;; *)", "case $V in kzp|kza|kzn|kzan|kzg|kzga|kzs15|kzs10) ;; *)")
rep("・kzga = kzg + 片側の止め\n", "・kzga = kzg + 片側の止め・kzs15 / kzs10 = kzp + 並進の指令の立ち上がりの上限 0.15 / 0.10(sl_patch.py)\n")
rep("  case $V in kzg|kzga) ./venv/bin/python $P/hg_patch.py $S/ps_meas.py || exit 1 ;; esac\n",
    "  case $V in kzg|kzga) ./venv/bin/python $P/hg_patch.py $S/ps_meas.py || exit 1 ;; esac\n"
    "  case $V in kzs15) ./venv/bin/python $P/sl_patch.py $S/ps_meas.py 0.15 || exit 1 ;; kzs10) ./venv/bin/python $P/sl_patch.py $S/ps_meas.py 0.10 || exit 1 ;; esac\n")
rep("  case $V in kzp|kza|kzg|kzga) for f in yc_book.pt", "  case $V in kzp|kza|kzg|kzga|kzs15|kzs10) for f in yc_book.pt")
rep('echo "$V: サーバ $(wc -l',
    "case $V in kzs15) grep -q '^    SLEW = 0.15 ' $S/policy_server.py || { echo \"★ SLEW が無い\"; exit 1; } ;; kzs10) grep -q '^    SLEW = 0.1 ' $S/policy_server.py || { echo \"★ SLEW が無い\"; exit 1; } ;; *) grep -q 'self\\.SLEW' $S/policy_server.py && { echo \"★ SLEW が入っている\"; exit 1; } ;; esac\n"
    'echo "$V: サーバ $(wc -l')
open(p, "w").write(s); print("ok")
