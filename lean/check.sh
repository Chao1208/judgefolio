#!/bin/sh
# JudgeFolio 形式化证明 · 一次跑完三步检查
# 用法：在本目录 `sh check.sh`。任何一步失败，退出码非 0。
#   1. lake build                      全部模块从源码编译（不含 sorry 才能无警告通过）
#   2. lake env lean AxiomCheck.lean   全部常量只依赖 propext、Classical.choice、Quot.sound
#   3. lake env leanchecker <模块>      逐模块把已编译的声明交给内核重放
set -e
cd "$(dirname "$0")"
lake build
lake env lean AxiomCheck.lean
for m in Basic Tangency Lemma1 Prop1 Prop2 Cor1 PostDefs Cor2 Prop3 Prop4 Prop4Post InfoBoundary B1; do
  lake env leanchecker "JudgeFolio.$m"
  echo "leanchecker JudgeFolio.$m: ok"
done
echo "ALL CHECKS PASSED"
