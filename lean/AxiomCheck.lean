/-
JudgeFolio formalization: axiom check script
Usage: first run `lake build` in this directory, then `lake env lean AxiomCheck.lean`.
For every constant in the modules `JudgeFolio.*` (definitions and theorems, including private
and auto-generated auxiliary constants), the script collects the axioms it depends on. Any axiom
other than `propext`, `Classical.choice`, `Quot.sound` (including `sorryAx`, user-defined axioms,
and the axioms introduced by `native_decide`) is listed under violations; if there is a
violation, this file raises an error and `lean` exits with a nonzero code.
This file is not part of the `JudgeFolio` library, and `lake build` does not compile it.

This script checks axioms only. A declaration added to the environment without the kernel check
(for example with `debug.skipKernelTC`) depends on no axiom and cannot be seen here; that kind is
checked by kernel replay: `lake env leanchecker JudgeFolio.<module>` (run module by module).
To run the three steps together, see `check.sh`.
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
        -- if the constant is itself an axiom and `collectAxioms` does not list it, record it
        if ci matches .axiomInfo _ then
          unless axs.contains name do bad := bad.push (name, name)
    | none => pure ()
  logInfo m!"constants checked: {nAll} (theorems: {nThm}); axioms used: {used.toList}; violations: {bad}"
  unless bad.isEmpty do
    throwError "axiom check failed: {bad.size} violation(s)"
