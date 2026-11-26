#!/bin/zsh
# 11/15 夜 本(STUDY)の課題を追跡つきで直評価: 届かない・真上で降りないの中身(見当と本当の差・向き・指が触れている物)
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "books $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tr.sh work/t3lite/books_gh.txt books_gh EVAL_EPS=2 TRACE4=10 TRACE_FCON=1 FXEND=1
rm -f $L; echo "$(date +%H:%M) BOOKS_DONE"
