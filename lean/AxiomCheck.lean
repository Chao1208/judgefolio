/-
JudgeFolio 形式化证明 · 公理检查脚本
用法：先在本目录 `lake build`，再 `lake env lean AxiomCheck.lean`。
对 `JudgeFolio.*` 各模块里的每个常量（定义与定理，含 private 与自动生成的辅助常量）收集它依赖的公理，
除 `propext`、`Classical.choice`、`Quot.sound` 之外的（包括 `sorryAx`、自定义公理、`native_decide`
引入的公理）都列在 violations 里；有违规时本文件报错，`lean` 的退出码非 0。
本文件不属于 `JudgeFolio` 库，`lake build` 不编译它。

这个脚本只查公理。绕过内核检查放进环境的声明（例如 `debug.skipKernelTC`）不依赖任何公理，
这里看不出来；那一类由内核重放来查：`lake env leanchecker JudgeFolio.<模块>`（逐模块跑）。
三步一起跑见 `check.sh`。
-/
import JudgeFolio
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut bad : Array (Name × Name) := #[]
  let mut nThm := 0
  let mut nAll := 0
  let mut used : Lean.NameSet := {}
  for (name, ci) in env.constants.toList do
    match env.getModuleFor? name with
    | some mod =>
      if (`JudgeFolio).isPrefixOf mod then
        nAll := nAll + 1
        if ci matches .thmInfo _ then nThm := nThm + 1
        let axs ← Lean.collectAxioms name
        for a in axs do
          used := used.insert a
          unless allowed.contains a do bad := bad.push (name, a)
        -- 常量自身是公理而 `collectAxioms` 没有把它列出时，单独记一条
        if ci matches .axiomInfo _ then
          unless axs.contains name do bad := bad.push (name, name)
    | none => pure ()
  logInfo m!"constants checked: {nAll} (theorems: {nThm}); axioms used: {used.toList}; violations: {bad}"
  unless bad.isEmpty do
    throwError "axiom check failed: {bad.size} violation(s)"
