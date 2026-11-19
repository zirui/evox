import Std
import Lean.Elab.Tactic.Omega

namespace Schedule

inductive Op where
  | loadA | loadB | waitVM | storeA | storeB | waitLDS
  | publish | readA | readB | mfma | retire | globalStore
  deriving DecidableEq, BEq, Repr
open Op

def load (b : Bool) : Op := if b then loadB else loadA
def store (b : Bool) : Op := if b then storeB else storeA
def read (b : Bool) : Op := if b then readB else readA
def pos (s : List Op) (o : Op) : Nat := s.idxOf o
def required : List Op := [loadA, loadB, storeA, storeB, publish, readA, readB, mfma, retire]

-- Positions and witnesses refer to the actual list, never candidate annotations.
def Valid (s : List Op) : Prop :=
  (∀ o ∈ required, pos s o < s.length ∧ s.count o = 1) ∧
  (∀ b : Bool, ∃ i : Fin s.length, s[i] = waitVM ∧
    pos s (load b) < i.val ∧ i.val < pos s (store b)) ∧
  (∃ i : Fin s.length, s[i] = waitLDS ∧
    (∀ b : Bool, pos s (store b) < i.val) ∧ i.val < pos s publish) ∧
  (∀ b : Bool, pos s publish < pos s (read b)) ∧
  (∃ i : Fin s.length, s[i] = waitLDS ∧
    (∀ b : Bool, pos s (read b) < i.val) ∧
    i.val < pos s mfma ∧ i.val < pos s retire)
instance (s : List Op) : Decidable (Valid s) := by unfold Valid; infer_instance

-- Regression fixtures do not restrict the actual operation-list binding.
def canonical : List Op :=
  [loadA, loadB, waitVM, storeA, storeB, waitLDS, publish,
   readA, readB, waitLDS, mfma, retire]
theorem canonical_valid : Valid canonical := by decide
theorem stores_reordered_valid : Valid
    [loadA, loadB, waitVM, storeB, storeA, waitLDS, publish,
     readA, readB, waitLDS, mfma, retire] := by decide
theorem retire_before_mfma_valid : Valid
    [loadA, loadB, waitVM, storeA, storeB, waitLDS, publish,
     readA, readB, waitLDS, retire, mfma] := by decide
theorem extra_zero_wait_valid : Valid (waitLDS :: canonical ++ [waitVM]) := by decide
theorem missing_vm_rejected : ¬ Valid (canonical.filter (· != waitVM)) := by decide
theorem missing_publish_rejected : ¬ Valid (canonical.filter (· != publish)) := by decide
theorem missing_retire_rejected : ¬ Valid (canonical.filter (· != retire)) := by decide
theorem lds_cannot_replace_vm : ¬ Valid
    (canonical.map (fun o => if o = waitVM then waitLDS else o)) := by decide
theorem vm_cannot_replace_lds : ¬ Valid
    (canonical.map (fun o => if o = waitLDS then waitVM else o)) := by decide

-- Zero drains a counter class, not a named token. MFMA has no memory effect.
def drain : Op → Option Op
  | loadA | loadB | globalStore => some waitVM
  | storeA | storeB | readA | readB => some waitLDS
  | _ => none
def Ready (s : List Op) (o consumer : Op) : Prop :=
  pos s consumer < s.length ∧ ∃ i : Fin s.length, drain o = some s[i] ∧
    pos s o < i.val ∧ i.val < pos s consumer
instance (s : List Op) (o consumer : Op) : Decidable (Ready s o consumer) := by unfold Ready; infer_instance

variable {waves : Nat}

def active (producers : Bool → List Nat) (w : Fin waves) : Op → Prop
  | loadA | storeA | globalStore => w.val ∈ producers false
  | loadB | storeB => w.val ∈ producers true
  | _ => True

-- Abstract ranks, NOT physical cycles. Assume all waves complete the same finite
-- loop without early exit. `ret` is control return, NOT arithmetic completion.
-- `complete` aggregates all participating lane/column effects.
structure Execution (waves : Nat) (producers : Bool → List Nat) (s : List Op) (epochs : Nat) where
  issue : Fin waves → Nat → Nat → Nat
  ret : Fin waves → Nat → Nat → Nat
  complete : Fin waves → Nat → Op → Nat
  issue_return : ∀ w q i, q < epochs → i < s.length → issue w q i ≤ ret w q i
  in_wave : ∀ w q i j, q < epochs → i < j → j < s.length → ret w q i < issue w q j
  memory_issue : ∀ w q o z, q < epochs → pos s o < s.length → active producers w o → drain o = some z →
    issue w q (pos s o) ≤ complete w q o
  zero : ∀ w q o (i : Fin s.length), q < epochs → active producers w o →
    drain o = some s[i] → pos s o < i.val → complete w q o ≤ ret w q i.val
  full_barrier : ∀ w v q b, q < epochs → pos s b < s.length → b = publish ∨ b = retire →
    issue w q (pos s b) ≤ ret v q (pos s b)
  uniform_iteration : ∀ w q i j, q + 1 < epochs → i < s.length → j < s.length →
    ret w q i < issue w (q + 1) j

theorem load_store_active (producers : Bool → List Nat) (w : Fin waves) (b : Bool) :
    active producers w (store b) → active producers w (load b) := by cases b <;> simp [active, store, load]
theorem load_drain (b : Bool) : drain (load b) = some waitVM := by cases b <;> rfl
theorem store_drain (b : Bool) : drain (store b) = some waitLDS := by cases b <;> rfl
theorem read_drain (b : Bool) : drain (read b) = some waitLDS := by cases b <;> rfl
theorem read_active (producers : Bool → List Nat) (w : Fin waves) (b : Bool) :
    active producers w (read b) := by cases b <;> trivial
theorem mfma_no_memory : drain mfma = none := rfl

theorem ready_before_issue {producers : Bool → List Nat} {s : List Op} {n : Nat} {o consumer : Op}
    (h : Ready s o consumer) (e : Execution waves producers s n)
    (w : Fin waves) (q : Nat) (hq : q < n) (ha : active producers w o) :
    e.complete w q o < e.issue w q (pos s consumer) := by
  obtain ⟨hu, i, hd, hli, hiu⟩ := h
  exact Nat.lt_of_le_of_lt (e.zero w q o i hq ha hd hli) (e.in_wave w q i.val _ hq hiu hu)

theorem global_ready_before_store {producers : Bool → List Nat} {s : List Op} {n : Nat}
    (h : Valid s) (e : Execution waves producers s n)
    (w : Fin waves) (q : Nat) (b : Bool) (hq : q < n) (ha : active producers w (store b)) :
    e.complete w q (load b) < e.issue w q (pos s (store b)) := by
  obtain ⟨i, hi, hli, his⟩ := h.2.1 b
  have hb := (h.1 (store b) (by cases b <;> simp [store, required])).1
  exact ready_before_issue (o := load b) (consumer := store b) ⟨hb, i, (by rw [hi]; exact load_drain b), hli, his⟩
    e w q hq (load_store_active producers w b ha)

theorem publication {producers : Bool → List Nat} {s : List Op} {n : Nat}
    (h : Valid s) (e : Execution waves producers s n)
    (producer consumer : Fin waves) (q : Nat) (a b : Bool)
    (hq : q < n) (ha : active producers producer (store a)) :
    e.complete producer q (store a) < e.issue consumer q (pos s (read b)) := by
  obtain ⟨i, hi, hsi, hip⟩ := h.2.2.1
  have hc := e.zero producer q (store a) i hq ha
    (by rw [hi]; exact store_drain a) (hsi a)
  have hp := (h.1 publish (by simp [required])).1
  have hr := (h.1 (read b) (by cases b <;> simp [read, required])).1
  have h1 := e.in_wave producer q i.val _ hq hip hp
  have h2 := e.full_barrier producer consumer q publish hq hp (Or.inl rfl)
  have h3 := e.in_wave consumer q _ _ hq (h.2.2.2.1 b) hr
  omega

theorem retirement {producers : Bool → List Nat} {s : List Op} {n : Nat}
    (h : Valid s) (e : Execution waves producers s n)
    (reader producer : Fin waves) (q : Nat) (a b : Bool)
    (hq : q + 1 < n) (_ha : active producers producer (store b)) :
    e.complete reader q (read a) < e.issue producer (q + 1) (pos s (store b)) := by
  obtain ⟨i, hi, hri, _, hit⟩ := h.2.2.2.2
  have hq' : q < n := by omega
  have hc := e.zero reader q (read a) i hq' (read_active producers reader a)
    (by rw [hi]; exact read_drain a) (hri a)
  have ht := (h.1 retire (by simp [required])).1
  have hs := (h.1 (store b) (by cases b <;> simp [store, required])).1
  have h1 := e.in_wave reader q i.val _ hq' hit ht
  have h2 := e.full_barrier reader producer q retire hq' ht (Or.inr rfl)
  have h3 := e.uniform_iteration producer q _ _ hq ht hs
  omega

theorem operands_ready_before_mfma {producers : Bool → List Nat} {s : List Op} {n : Nat}
    (h : Valid s) (e : Execution waves producers s n)
    (w : Fin waves) (q : Nat) (b : Bool) (hq : q < n) :
    e.complete w q (read b) < e.issue w q (pos s mfma) := by
  obtain ⟨i, hi, hri, him, _⟩ := h.2.2.2.2
  have hc := e.zero w q (read b) i hq (read_active producers w b)
    (by rw [hi]; exact read_drain b) (hri b)
  have hm := (h.1 mfma (by simp [required])).1
  exact Nat.lt_of_le_of_lt hc (e.in_wave w q _ _ hq him hm)

-- Lockstep ranks give a concrete satisfying execution (not a termination proof).
-- Memory completes one rank after issue; instruction return is two ranks after.
def lockstep (waves : Nat) (producers : Bool → List Nat) (s : List Op) (n : Nat) : Execution waves producers s n where
  issue := fun _ q i => q * (3 * s.length) + 3 * i
  ret := fun _ q i => q * (3 * s.length) + 3 * i + 2
  complete := fun _ q o => q * (3 * s.length) + 3 * pos s o + 1
  issue_return := by intros; omega
  in_wave := by intros; omega
  memory_issue := by intros; omega
  zero := by intros; omega
  full_barrier := by intros; omega
  uniform_iteration := by
    intros w q i j hq hi hj
    simp only [Nat.add_mul, Nat.one_mul]
    omega

theorem canonical_nonvacuous (hw : 0 < waves) :
    ∃ e : Execution waves (fun _ => List.range waves) canonical 16,
      e.complete ⟨0, hw⟩ 0 loadA < e.issue ⟨0, hw⟩ 0 (pos canonical storeA) :=
  ⟨lockstep waves (fun _ => List.range waves) canonical 16,
    global_ready_before_store canonical_valid (lockstep waves (fun _ => List.range waves) canonical 16)
      ⟨0, hw⟩ 0 false (by decide) (by simpa [active, store] using hw)⟩

#print axioms canonical_valid
#print axioms stores_reordered_valid
#print axioms retire_before_mfma_valid
#print axioms extra_zero_wait_valid
#print axioms missing_vm_rejected
#print axioms missing_publish_rejected
#print axioms missing_retire_rejected
#print axioms lds_cannot_replace_vm
#print axioms vm_cannot_replace_lds
#print axioms load_store_active
#print axioms load_drain
#print axioms store_drain
#print axioms read_drain
#print axioms read_active
#print axioms mfma_no_memory
#print axioms ready_before_issue
#print axioms global_ready_before_store
#print axioms publication
#print axioms retirement
#print axioms operands_ready_before_mfma
#print axioms lockstep
#print axioms canonical_nonvacuous
end Schedule
