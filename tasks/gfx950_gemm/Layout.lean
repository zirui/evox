import Std
import Lean.Elab.Tactic.Omega

/- Arithmetic over unbounded Nat, with half-open byte intervals [offset, offset+width).
   These formulas do not model floating point, instructions, races, or translation.
   Alignment below is relative to a base; absolute alignment needs an aligned base. -/
namespace Layout

def row (w l j : Nat) : Nat := 16*w + 4*(l/16) + j
def col (l c : Nat) : Nat := 16*c + l%16

theorem local_bounds (w l j c columns : Nat)
    (hw : w < 2) (hl : l < 64) (hj : j < 4) (hc : c < columns) :
    row w l j < 32 ∧ col l c < 16*columns := by
  unfold row col
  constructor <;> omega

theorem ownership_injective (w l j c w' l' j' c' : Nat)
    (hl : l < 64) (hj : j < 4) (hl' : l' < 64) (hj' : j' < 4)
    (hr : row w l j = row w' l' j') (hn : col l c = col l' c') :
    w = w' ∧ l = l' ∧ j = j' ∧ c = c' := by
  unfold row col at *
  repeat' apply And.intro
  all_goals omega

-- The witnesses are explicit, not a finite enumeration of a particular tile.
theorem coverage_inverse (r n columns : Nat) (hr : r < 32) (hn : n < 16*columns) :
    r/16 < 2 ∧ 16*((r/4)%4) + n%16 < 64 ∧ r%4 < 4 ∧ n/16 < columns ∧
    row (r/16) (16*((r/4)%4) + n%16) (r%4) = r ∧
    col (16*((r/4)%4) + n%16) (n/16) = n := by
  unfold row col
  repeat' apply And.intro
  all_goals omega

theorem independent_output_columns (l l' c d : Nat) (hcd : c ≠ d) :
    col l c ≠ col l' d := by
  unfold col
  omega

def aCopy (t : Nat) : Nat := 2*((t/4)*32 + 8*(t%4))
def bCopy (l : Nat) : Nat := 2*((l/4)*32 + 8*(l%4))
def aRead (w l : Nat) : Nat := 2*((16*w + l%16)*32 + 8*(l/16))
def bRead (c l : Nat) : Nat := 1024*c + 2*((l%16)*32 + 8*(l/16))

theorem a_copy_linear (t : Nat) : aCopy t = 16*t := by
  unfold aCopy
  omega

theorem a_copy_vector (t : Nat) (ht : t < 128) :
    aCopy t + 16 ≤ 2048 ∧ aCopy t % 16 = 0 := by
  rw [a_copy_linear]
  constructor <;> omega

theorem b_copy_vector (l : Nat) (hl : l < 64) :
    bCopy l = 16*l ∧ bCopy l + 16 ≤ 1024 ∧ bCopy l % 16 = 0 := by
  unfold bCopy
  repeat' apply And.intro
  all_goals omega

theorem a_read_vector (w l : Nat) (hw : w < 2) (hl : l < 64) :
    aRead w l + 16 ≤ 2048 ∧ aRead w l % 16 = 0 := by
  unfold aRead
  constructor <;> omega

theorem b_read_vector (c l columns : Nat) (hl : l < 64) (hc : c < columns) :
    1024*c ≤ bRead c l ∧ bRead c l + 16 ≤ 1024*(c+1) ∧
    bRead c l + 16 ≤ 1024*columns ∧ bRead c l % 16 = 0 := by
  unfold bRead
  repeat' apply And.intro
  all_goals omega

theorem b_copy_fragment_vector (c l columns : Nat) (hl : l < 64) (hc : c < columns) :
    1024*c ≤ 1024*c + bCopy l ∧ 1024*c + bCopy l + 16 ≤ 1024*(c+1) ∧
    1024*c + bCopy l + 16 ≤ 1024*columns ∧ (1024*c + bCopy l) % 16 = 0 := by
  unfold bCopy
  repeat' apply And.intro
  all_goals omega

-- Disjoint slots imply disjoint accesses, independently of the access formula.
theorem disjoint_slots (abase bbase a b aw bw x : Nat)
    (hslots : abase + 2048 ≤ bbase) (ha : a + aw ≤ 2048)
    (hax : abase + a ≤ x ∧ x < abase + a + aw) :
    ¬ (bbase + b ≤ x ∧ x < bbase + b + bw) := by
  omega

theorem disjoint_b_fragments (base c d a b aw bw x : Nat)
    (hcd : c < d) (ha : a + aw ≤ 1024)
    (hax : base + 1024*c + a ≤ x ∧ x < base + 1024*c + a + aw) :
    ¬ (base + 1024*d + b ≤ x ∧ x < base + 1024*d + b + bw) := by
  omega

theorem independent_b_reads (c d l l' : Nat) (hcd : c < d) (hl : l < 64) :
    bRead c l + 16 ≤ bRead d l' := by
  unfold bRead
  omega

theorem a_b_reads_disjoint (abase bbase w l c l' : Nat)
    (hslots : abase + 2048 ≤ bbase) (hw : w < 2) (hl : l < 64) :
    abase + aRead w l + 16 ≤ bbase + bRead c l' := by
  have ha := (a_read_vector w l hw hl).1
  omega

theorem a_b_copies_disjoint (abase bbase t c l : Nat)
    (hslots : abase + 2048 ≤ bbase) (ht : t < 128) :
    abase + aCopy t + 16 ≤ bbase + 1024*c + bCopy l := by
  have ha := (a_copy_vector t ht).1
  omega

-- An optional arithmetic extension for exactly three static shapes.
def staticShape (M N K : Nat) : Prop :=
  (M = 128 ∧ N = 512 ∧ K = 512) ∨
  (M = 8192 ∧ N = 576 ∧ K = 7168) ∨
  (M = 4096 ∧ N = 6144 ∧ K = 4096)

def aGlobal (K by_ q t : Nat) : Nat :=
  2*((32*by_ + t/4)*K + 32*q + 8*(t%4))
def wGlobal (K columns bx c q l : Nat) : Nat :=
  2*((16*columns*bx + 16*c + l/4)*K + 32*q + 8*(l%4))
def cStore (N columns bx by_ w l j c : Nat) : Nat :=
  2*((32*by_ + row w l j)*N + 16*columns*bx + col l c)

theorem static_global_vectors (M N K columns bx by_ q t l w c j : Nat)
    (hs : staticShape M N K) (hcols : columns = 1 ∨ columns = 2 ∨ columns = 4)
    (hbx : bx < N/(16*columns)) (hby : by_ < M/32) (hq : q < K/32)
    (ht : t < 128) (hl : l < 64) (hw : w < 2) (hc : c < columns) (hj : j < 4) :
    aGlobal K by_ q t + 16 ≤ 2*M*K ∧ aGlobal K by_ q t % 16 = 0 ∧
    wGlobal K columns bx c q l + 16 ≤ 2*N*K ∧ wGlobal K columns bx c q l % 16 = 0 ∧
    cStore N columns bx by_ w l j c + 2 ≤ 2*M*N ∧ cStore N columns bx by_ w l j c % 2 = 0 ∧
    2*M*K < 2^32 ∧ 2*N*K < 2^32 ∧ 2*M*N < 2^32 := by
  rcases hs with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  all_goals rcases hcols with rfl | rfl | rfl
  all_goals unfold aGlobal wGlobal cStore row col
  all_goals repeat' apply And.intro
  all_goals omega

-- Contiguous K partitions cover each original step once; no FP associativity claim.
theorem partition_index (steps parts p q : Nat)
    (hs : steps = 16 ∨ steps = 224 ∨ steps = 128) (hp : parts = 1 ∨ parts = 2 ∨ parts = 4)
    (hpp : p < parts) (hq : q < steps/parts) :
    p*(steps/parts)+q < steps ∧ (p*(steps/parts)+q)/(steps/parts) = p ∧
    (p*(steps/parts)+q)%(steps/parts) = q := by
  rcases hs with rfl | rfl | rfl
  all_goals rcases hp with rfl | rfl | rfl
  all_goals repeat' apply And.intro
  all_goals omega

theorem partition_coverage (steps parts q : Nat)
    (hs : steps = 16 ∨ steps = 224 ∨ steps = 128) (hp : parts = 1 ∨ parts = 2 ∨ parts = 4)
    (hq : q < steps) :
    q/(steps/parts) < parts ∧ q%(steps/parts) < steps/parts ∧
    (q/(steps/parts))*(steps/parts)+q%(steps/parts) = q := by
  rcases hs with rfl | rfl | rfl
  all_goals rcases hp with rfl | rfl | rfl
  all_goals repeat' apply And.intro
  all_goals omega

-- Global owners include the workgroup, thread, column fragment and row component.
theorem global_output_injective
    (M N K columns bx by_ t c j bx' by' t' c' j' : Nat)
    (hs : staticShape M N K) (hcols : columns = 1 ∨ columns = 2 ∨ columns = 4)
    (hbx : bx < N/(16*columns)) (hby : by_ < M/32)
    (ht : t < 128) (hc : c < columns) (hj : j < 4)
    (hbx' : bx' < N/(16*columns)) (hby' : by' < M/32)
    (ht' : t' < 128) (hc' : c' < columns) (hj' : j' < 4)
    (heq : cStore N columns bx by_ (t/64) (t%64) j c =
      cStore N columns bx' by' (t'/64) (t'%64) j' c') :
    bx = bx' ∧ by_ = by' ∧ t = t' ∧ c = c' ∧ j = j' := by
  rcases hs with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  all_goals rcases hcols with rfl | rfl | rfl
  all_goals unfold cStore row col at heq
  all_goals repeat' apply And.intro
  all_goals omega

-- Euclidean division selects the tile; the local inverse selects its owner.
theorem global_output_coverage (M N K columns m n : Nat)
    (hs : staticShape M N K) (hcols : columns = 1 ∨ columns = 2 ∨ columns = 4)
    (hm : m < M) (hn : n < N) :
    ∃ bx by_ t c j : Nat,
      bx < N/(16*columns) ∧ by_ < M/32 ∧ t < 128 ∧ c < columns ∧ j < 4 ∧
      cStore N columns bx by_ (t/64) (t%64) j c = 2*(m*N+n) := by
  refine ⟨n/(16*columns), m/32,
    64*((m%32)/16) + 16*(((m%32)/4)%4) + (n%(16*columns))%16,
    (n%(16*columns))/16, (m%32)%4, ?_⟩
  rcases hs with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  all_goals rcases hcols with rfl | rfl | rfl
  all_goals unfold cStore row col
  all_goals repeat' apply And.intro
  all_goals omega

#print axioms global_output_injective
#print axioms global_output_coverage
#print axioms partition_index
#print axioms partition_coverage
#print axioms local_bounds
#print axioms ownership_injective
#print axioms coverage_inverse
#print axioms independent_output_columns
#print axioms a_copy_linear
#print axioms a_copy_vector
#print axioms b_copy_vector
#print axioms a_read_vector
#print axioms b_read_vector
#print axioms b_copy_fragment_vector
#print axioms disjoint_slots
#print axioms disjoint_b_fragments
#print axioms independent_b_reads
#print axioms a_b_reads_disjoint
#print axioms a_b_copies_disjoint
#print axioms static_global_vectors
end Layout
