#!/bin/sh
# JudgeFolio formalization: run the three checks in one go
# Usage: run `sh check.sh` in this directory. If any step fails, the exit code is nonzero.
#   1. lake build                      compiles all modules from source (it passes without
#                                      warnings only if there is no sorry)
#   2. lake env lean AxiomCheck.lean   all constants depend only on propext, Classical.choice,
#                                      Quot.sound
#   3. lake env leanchecker <module>   the kernel replays the compiled declarations, module by
#                                      module
set -e
cd "$(dirname "$0")"
lake build
lake env lean AxiomCheck.lean
for m in Basic Tangency Lemma1 Prop1 Prop2 Cor1 PostDefs Cor2 Prop3 Prop4 Prop4Post InfoBoundary B1; do
  lake env leanchecker "JudgeFolio.$m"
  echo "leanchecker JudgeFolio.$m: ok"
done
echo "ALL CHECKS PASSED"
