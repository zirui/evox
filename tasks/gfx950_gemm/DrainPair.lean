import Std

namespace DrainPair

-- Project the VM queue through the only admitted instruction forms. No
-- instruction in this fragment issues a new request or touches a register.
def exec (word pending : Nat) : Option Nat :=
  if word = 0xbf8c0f70 then some 0
  else if word = 0xbf800000 then some pending
  else none

def run (words : List Nat) (entry pending : Nat) : Option Nat :=
  (words.drop entry).foldlM (fun n w => exec w n) pending

-- Prove the drain for either entry instruction, not just for a path which
-- reaches the first slot. ABI, control flow and bytes outside are sealed.
def Preserved (base candidate : List Nat) : Prop :=
  ∀ (entry : Fin 2) (pending : Nat),
    run base entry.val pending = some 0 ∧ run candidate entry.val pending = some 0

theorem coalesce : Preserved [0xbf8c0f70, 0xbf8c0f70] [0xbf800000, 0xbf8c0f70] := by
  intro i pending
  have h : i.val = 0 ∨ i.val = 1 := by omega
  rcases h with h | h <;> simp [run, exec, h]

theorem unchanged : Preserved [0xbf8c0f70, 0xbf8c0f70] [0xbf8c0f70, 0xbf8c0f70] := by
  intro i pending
  exact ⟨(coalesce i pending).1, (coalesce i pending).1⟩

end DrainPair
