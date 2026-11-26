#!/bin/zsh
# ★ 11/20 T3 の積み上げ版(Pod の測定用の写し kzp / kza / kzn / kzan)を提出の形に組み立てる。usage: mk_t3kz.sh <kzp|kza|kzn|kzan> [zip]
#   サーバ: work/t3lite/pod7/srv/t3sub_s6q_ft23b_kzp/policy_server.py(Pod から持ち帰った測定用)→(kza・kzan は za_patch.py で片側の止め)→ sub_strip.py で測定専用の行を抜く。
#   重み: 基準 work/t3sub_s6q_ft23b/model_weights(qwen_req は入れない = 聞き直しなし。Pod の測定 T3_NOFIRE と同じ動き)+ pod7/w の kh・jev_place(+ kzp・kza は yc_book・yc_fp)。
#   置き場 work/t3sub_<名>s(重みはリンク)。第 2 引数 zip のときだけ work/t3sub_<名>s.zip を作って静的検査(アップロードの直前に。消すときは台帳)。印 MK_T3KZ_DONE
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre || exit 1
V=$1; S=work/t3sub_${V}s; Z=$S.zip; B=work/t3sub_s6q_ft23b; W=work/t3lite/pod7/w; P=work/t3lite/pod7; FX2=${FX2:-work/t3lite/bake_ft24a}; RY=${RY:-work/t3lite/kindd/ry1.pt}; LIC=oft_gpu/licenses_r3/t3; [ $V = kzs15f ] && LIC=oft_gpu/licenses_r3/t3f; [[ $V == kzs15fd* ]] && LIC=oft_gpu/licenses_r3/t3fd; RQD=$B/model_weights/qwen_req; [[ $V == kzs15fd* ]] && RQD=work/t3lite/bake_ft25r; REQ=${REQ:-$RQD}   # ★ 11/22 kzs15fd 系の聞き直しの読み手の既定は ft25r(REQ を渡し忘れて古い読み手で zip を作った → 2 マグ 6 → 2/10)
# kzs15fd = kzs15f + 学んだ「終わり」で聞き直し(kzd と同じ門 dg_patch.py + head_d5D.pt + 聞き直しの読み手 qwen_req。読み手の置き場は REQ = 全部重ねの画で教え直した版を渡す。backlog #1・#2)。Qwen 5 本
# kzs15f = kzs15 + 什器の点だけを答える 4 本目の Qwen(11/21 全部重ねの画で教え直した版。pod7/fx2_patch.py。型の頭と 3 本目はそのまま)。4 本目の置き場は FX2
# kzh15 = kzs15 + 学習し直した頭 head_f3n(11/21 v7h。サーバは kzs15 と同一、頭のファイルだけ違う。終わりの枝 dnet は無い = 聞き直しなしの版では使わない)
X=""; [[ $V == kzs15fdcgy* ]] && X=${V#kzs15fdcgy}; [[ $X =~ '^c?[zm]?f?w?h?r?t?$' ]] || { echo "★ 知らない字 $X(c z|m f w h をこの順で。f = 離す境目の這い止め(fp_patch・zf は不可)。m = 着地を段差 10cm 超のときだけ)"; exit 1; }   # ★ 11/23 kzs15fdcgy の後ろの字 = 重ねる直し: c 縁の寄せ(rc_patch .035・聞き直しの前だけ + rimc.pt)・z 着地(zp_patch .14 .035 3)・w 幅の和(ws_patch)・h 薄い縁つまみの持ち(hw_patch)。当てる順は測定用の写し al と同じ c → z → w → h
case $V in kzp|kza|kzn|kzan|kzg|kzga|kzs15|kzs10|kzd|kzh15|kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) ;; *) echo "★ 知らない版 $V"; exit 1 ;; esac   # kzg = kzp + 開く途中の指の誤読止め(hg_patch.py)・kzga = kzg + 片側の止め・kzs15 / kzs10 = kzp + 並進の指令の立ち上がりの上限 0.15 / 0.10(sl_patch.py)・kzd = kzp + 学んだ「終わり」で聞き直し(dg_patch.py の門 + head_d5D.pt + qwen_req)
if [ ! -e $S ]; then
  mkdir -p $S/model_weights; cp $B/requirements.txt $S/
  cp $P/srv/t3sub_s6q_ft23b_kzp/policy_server.py $S/ps_meas.py
  case $V in kza|kzan|kzga) ./venv/bin/python $P/za_patch.py $S/ps_meas.py 0.07 || exit 1 ;; esac
  case $V in kzg|kzga) ./venv/bin/python $P/hg_patch.py $S/ps_meas.py || exit 1 ;; esac
  case $V in kzs15|kzh15|kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) ./venv/bin/python $P/sl_patch.py $S/ps_meas.py 0.15 || exit 1 ;; kzs10) ./venv/bin/python $P/sl_patch.py $S/ps_meas.py 0.10 || exit 1 ;; esac
  case $V in kzd|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) ./venv/bin/python $P/dg_patch.py $S/ps_meas.py || exit 1 ;; esac
  case $V in kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) ./venv/bin/python $P/fx2_patch.py $S/ps_meas.py || exit 1 ;; esac
  case $V in kzs15fdc|kzs15fdcg|kzs15fdcgy*) ./venv/bin/python $P/cm_patch.py $S/ps_meas.py || exit 1 ;; esac   # ★ 11/22 kzs15fdc = kzs15fd + 聞き直しの逆投影は最初の絵のカメラのまま(pod7/cm_patch.py。配布の 2 マグ 4 → 6/10)
  case $V in kzs15fdcg|kzs15fdcgy*) ./venv/bin/python $P/gc_patch.py $S/ps_meas.py || exit 1 ;; esac   # ★ 11/22 kzs15fdcg = kzs15fdc + 開いていく途中の指を「持っている」と読まない(pod7/gc_patch.py。学習済み 46 → 48/60・学習外 25 → 25/80・配布 8 → 8/20・失 0)
  case $V in kzs15fdcgy*) ./venv/bin/python work/t3lite/ry3_patch.py $S/ps_meas.py || exit 1 ;; esac   # ★ 11/22 kzs15fdcgy = kzs15fdcg + 縁の型を、学習した網(ry.pt・ry_net.py)が「回してつまむ」と出したときだけ手首を回してつまむ(ry3_patch.py。開いた引き出しの中の椀。網が出さない回は kzs15fdcg とビット一致)。網の置き場は RY
  [[ $X == *c* ]] && { ./venv/bin/python work/t3lite/rc_patch.py $S/ps_meas.py .035 1 || exit 1; }
  [[ $X == *z* ]] && { ./venv/bin/python work/t3lite/zp_patch.py $S/ps_meas.py .14 .035 3 || exit 1; }
  [[ $X == *m* ]] && { ./venv/bin/python work/t3lite/zp_patch.py $S/ps_meas.py .14 .035 3 .10 || exit 1; }   # ★ 11/23 07:10 段差(掴んだ高さ − 置き場)10cm 超のときだけ着地を変える
  [[ $X == *zf* ]] && { echo "★ zf は不可(f は m と組む)"; exit 1; }
  [[ $X == *f* ]] && { ./venv/bin/python work/t3lite/fp_patch.py $S/ps_meas.py || exit 1; }   # ★ 11/23 08:50 離す境目の這い止め(段差 10cm 以下・置き場の真上でだけ下限を ZL + 2.5cm に)
  [[ $X == *w* ]] && { ./venv/bin/python work/t3lite/ws_patch.py $S/ps_meas.py || exit 1; }
  [[ $X == *h* ]] && { ./venv/bin/python work/t3lite/hw_patch.py $S/ps_meas.py || exit 1; }
  [[ $X == *r* ]] && { ./venv/bin/python work/t3lite/hr_patch.py $S/ps_meas.py || exit 1; }   # ★ 11/24 閉じ始めの誤読止め(指が開いたままの「持てた」は閉じの指令が 3 step 続いたあとだけ。対 120 本で得 1 失 0・ほか 119 本は不変)
  [[ $X == *t* ]] && { ./venv/bin/python work/t3lite/tw_patch.py $S/ps_meas.py || exit 1; }   # ★ 11/24 夜 時間切れの枝で固定の行動を返さない(普段の動きは元と全桁一致)
  ./venv/bin/python $P/sub_strip.py $S/ps_meas.py $S/policy_server.py || { echo "★ 抜き取り失敗"; exit 1; }
  rm -f $S/ps_meas.py
  for f in cam.pt cams.json dinov2 fpn.pt fxh.pt head.pt kind.pt near.pt qwen qwen_fx qwen_place room.pt sense.pt yaw.pt yawmk.pt; do
    src=$B/model_weights/$f; { [ $V = kzd ] || [[ $V == kzs15fd* ]]; } && [ $f = head.pt ] && src=work/t3lite/fxh/head_d5D.pt   # kzd の頭: 行動を出す net は head_d3 と同一・終わりの枝と門だけ違う
    [ $V = kzh15 ] && [ $f = head.pt ] && src=work/t3lite/v7h/head_f3n.pt   # kzh15 の頭: 置く側の手本を作り直して学習し直した頭
    [ -e $src ] || { echo "★ 重みが無い $f"; exit 1; }; ln -s ${$(echo $src):A} $S/model_weights/$f; done
  case $V in kzd|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) [ -e $REQ/model.safetensors ] || { echo "★ qwen_req が無い $REQ"; exit 1; }; ln -s ${$(echo $REQ):A} $S/model_weights/qwen_req ;; esac
  for f in kh.pt jev_place.pt; do ln -s $PWD/$W/$f $S/model_weights/$f; done
  case $V in kzp|kza|kzg|kzga|kzs15|kzs10|kzd|kzh15|kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) for f in yc_book.pt yc_fp.pt; do ln -s $PWD/$W/$f $S/model_weights/$f; done ;; esac
  case $V in kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) [ -e $FX2/model.safetensors ] || { echo "★ 4 本目が無い $FX2"; exit 1; }; ln -s $PWD/$FX2 $S/model_weights/qwen_fx2 ;; esac
  case $V in kzs15fdcgy*) [ -e $RY ] || { echo "★ 回してつまむ網が無い $RY"; exit 1; }; ln -s ${$(echo $RY):A} $S/model_weights/ry.pt ;; esac
  [[ $X == *c* ]] && { [ "$(md5 -q work/t3lite/rimc1.pt)" = 2346086a25e982d6dfeba26d539e5233 ] || { echo "★ rimc1.pt が違う"; exit 1; }; ln -s $PWD/work/t3lite/rimc1.pt $S/model_weights/rimc.pt; }
fi
chk() { if [[ $X == *$1* ]]; then grep -q "$2" $S/policy_server.py || { echo "★ $3 が無い"; exit 1; }; else grep -q "$2" $S/policy_server.py && { echo "★ $3 が入っている"; exit 1; }; fi; return 0; }
chk c 'self.rimc(h, ' "縁の寄せ"; chk z 'self.zps or (oh\[2\] <=' "着地"; chk m 'self.zps or (self.ZL - _tz > 0.1 and' "着地(段差 10cm 超)"; chk w 'self.sgl' "幅の和"; chk h 'self.hwp' "薄い縁つまみ"; chk r 'self.crn < 3' "閉じ始めの誤読止め"; chk t 'timeout=9.0' "時間切れの枝"; chk f 'self.fps' "這い止め"
if [[ $X == *c* ]]; then [ -e $S/model_weights/rimc.pt ] && grep -q 'abs(-r0\[1\] - _u \* _R) < .05 and not self.nrq' $S/policy_server.py || { echo "★ rimc.pt か「聞き直しの前だけ」が無い"; exit 1; }; else [ -e $S/model_weights/rimc.pt ] && { echo "★ rimc.pt が入っている"; exit 1; }; fi
grep -q 'zpl=bool\|fps=bool\|rcn=\|timeout=170' $S/policy_server.py && { echo "★ 測定用の欄か 170 秒待ちが残っている"; exit 1; }
case $V in kzd|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) [ -e $S/model_weights/qwen_req/model.safetensors ] || { echo "★ qwen_req が無い"; exit 1; }; grep -q "self.dgate(hh)" $S/policy_server.py || { echo "★ 終わりの門が無い"; exit 1; }
    [ "$(md5 -q $S/model_weights/head.pt)" = ba225a892f1f5cafa538afc1c5e19d75 ] || { echo "★ 頭が head_d5D でない"; exit 1; } ;;
  *) [ -e $S/model_weights/qwen_req ] && { echo "★ qwen_req が入っている"; exit 1; }; grep -q "dgate" $S/policy_server.py && { echo "★ 終わりの門が入っている"; exit 1; } ;; esac
grep -q 'T3_XLOG\|T3_DBG\|T3_NOFIRE\|T3_SHARE\|T3_HEAD\|T3_KLOG\|T3_CAMF\|T3_NOFAR\|T3_FLOG\|_flog\|_sh\b' $S/policy_server.py && { echo "★ 測定用の行が残っている"; exit 1; }
grep -q '^    ZC = 0.005' $S/policy_server.py || { echo "★ ZC が無い"; exit 1; }
case $V in kza|kzan|kzga) grep -q '^    ZD = 0.07' $S/policy_server.py || { echo "★ ZD が無い"; exit 1; } ;; *) grep -q 'self\.ZD' $S/policy_server.py && { echo "★ ZD が入っている"; exit 1; } ;; esac
grep -rl "/Users/\|/root/" $S/policy_server.py $S/model_weights/*/config.json $S/model_weights/*.json 2>/dev/null && { echo "★ ユーザー名入りパス"; exit 1; }
case $V in kzg|kzga) grep -q 'self.gcmd > 0 and w < ww' $S/policy_server.py || { echo "★ 指の誤読止めが無い"; exit 1; } ;; *) grep -q 'self.gcmd > 0 and w < ww' $S/policy_server.py && { echo "★ 指の誤読止めが入っている"; exit 1; } ;; esac
case $V in kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) grep -q 'self.qwenf2 if self.qwenf2 is not None else self.qwenf' $S/policy_server.py && [ -e $S/model_weights/qwen_fx2/model.safetensors ] || { echo "★ 4 本目が無い"; exit 1; } ;; *) grep -q 'qwenf2' $S/policy_server.py && { echo "★ 4 本目の行が入っている"; exit 1; }; [ -e $S/model_weights/qwen_fx2 ] && { echo "★ qwen_fx2 が入っている"; exit 1; } ;; esac
case $V in kzs15fdc|kzs15fdcg|kzs15fdcgy*) grep -q 'self.cm0' $S/policy_server.py || { echo "★ カメラの持ち越しが無い"; exit 1; } ;; *) grep -q 'self.cm0' $S/policy_server.py && { echo "★ カメラの持ち越しが入っている"; exit 1; } ;; esac
case $V in kzs15fdcg|kzs15fdcgy*) grep -q '(self.nz or self.gcmd > 0) and w < ww' $S/policy_server.py || { echo "★ 開く途中の指の止めが無い"; exit 1; } ;; *) grep -q '(self.nz or self.gcmd > 0) and w < ww' $S/policy_server.py && { echo "★ 開く途中の指の止めが入っている"; exit 1; } ;; esac
case $V in kzs15fdcgy*) grep -q 'self.rynet(h, g)' $S/policy_server.py && grep -q 'if _th: y\[0\], y\[1\]' $S/policy_server.py && [ -e $S/model_weights/ry.pt ] || { echo "★ 回してつまむ網が無い"; exit 1; } ;; *) grep -q 'rynet' $S/policy_server.py || [ -e $S/model_weights/ry.pt ] && { echo "★ 回してつまむ網が入っている"; exit 1; } ;; esac
case $V in kzs15|kzh15|kzs15f|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) grep -q '^    SLEW = 0.15 ' $S/policy_server.py || { echo "★ SLEW が無い"; exit 1; } ;; kzs10) grep -q '^    SLEW = 0.1 ' $S/policy_server.py || { echo "★ SLEW が無い"; exit 1; } ;; *) grep -q 'self\.SLEW' $S/policy_server.py && { echo "★ SLEW が入っている"; exit 1; } ;; esac
case $V in kzh15) [ "$(md5 -q $S/model_weights/head.pt)" = bff3f97d947872db713b8cedb99684c2 ] || { echo "★ 頭が head_f3n でない"; exit 1; } ;; kzd|kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) ;; *) [ "$(md5 -q $S/model_weights/head.pt)" = "$(md5 -q $B/model_weights/head.pt)" ] || { echo "★ 頭が head_d3 でない"; exit 1; } ;; esac
echo "$V: サーバ $(wc -l < $S/policy_server.py) 行・重み $(ls $S/model_weights | wc -l | tr -d ' ') 個: $(ls $S/model_weights | tr '\n' ' ')"
if [ "${2:-}" = zip ]; then
  [ -e $Z ] && { echo "★ zip が既にある"; exit 1; }
  # ★ 11/21 権利の表記を一緒に入れる(oft_gpu/licenses_r3/t3: Qwen3.5-0.8B の追加学習 3 本 + DINOv2-small、Apache-2.0 の全文)。11/21 までの zip には入っていなかった。動きは変わらない
  case $V in kzd) echo "★ kzd は表記に qwen_req の行が無い → oft_gpu/licenses_r3/t3/THIRD_PARTY_LICENSES.md を直してから"; exit 1 ;; esac
  case $V in kzs15fd|kzs15fdc|kzs15fdcg|kzs15fdcgy*) grep -q "qwen_req" $LIC/THIRD_PARTY_LICENSES.md 2>/dev/null && grep -q "qwen_fx2" $LIC/THIRD_PARTY_LICENSES.md || { echo "★ 表記(t3fd)に qwen_req・qwen_fx2 の行が無い"; exit 1; } ;; esac
  for f in THIRD_PARTY_LICENSES.md LICENSE-Apache-2.0.txt; do src=$LIC/$f; [ -e $src ] || src=oft_gpu/licenses_r3/t3/$f; cp $src $S/$f || { echo "★ 表記が無い $f"; exit 1; }; done   # kzs15f は 4 本目の行のある表記(t3f)。Apache の全文は共通
  ( cd $S && zip -qr ../${S:t}.zip . -x '__pycache__/*' ) || { echo "★ zip 失敗"; exit 1; }
  ./venv/bin/python validate_submission.py --static $Z 2>&1 | tail -3
  unzip -l $Z | tail -1; ls -l $Z | awk '{print $5}'; shasum -a 256 $Z | cut -c1-64
fi
echo "MK_T3KZ_DONE"
