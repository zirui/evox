import Std
import Lean.Elab.Tactic.Omega

/- Arithmetic over unbounded Nat, with half-open byte intervals [offset, offset+width).
   These formulas do not model floating point, instructions, races, or translation.
   Alignment below is relative to a base; absolute alignment needs an aligned base. -/
namespace Layout

def row (w l j : Nat) : Nat := 16*w + 4*(l/16) + j
def col (l c : Nat) : Nat := 16*c + l%16

theorem local_bounds (w l j c waves columns : Nat)
    (hw : w < waves) (hl : l < 64) (hj : j < 4) (hc : c < columns) :
    row w l j < 16*waves ∧ col l c < 16*columns := by
  unfold row col
  constructor <;> omega

theorem ownership_injective (w l j c w' l' j' c' : Nat)
    (hl : l < 64) (hj : j < 4) (hl' : l' < 64) (hj' : j' < 4)
    (hr : row w l j = row w' l' j') (hn : col l c = col l' c') :
    w = w' ∧ l = l' ∧ j = j' ∧ c = c' := by
  unfold row col at *
  repeat' apply And.intro
  all_goals omega

-- Geometry assumptions are independent of the workload catalogue.
def staticShape (M N K waves columns : Nat) : Prop :=
  0 < M ∧ 0 < N ∧ 0 < K ∧ 0 < waves ∧ 0 < columns ∧
  M%(16*waves) = 0 ∧ N%(16*columns) = 0 ∧ K%32 = 0 ∧
  2*M*K < 2^32 ∧ 2*N*K < 2^32 ∧ 2*M*N < 2^32

private theorem pack_div (p stride offset : Nat) (h : offset < stride) :
    (p*stride+offset)/stride = p := by
  rw [Nat.add_comm (p*stride) offset, Nat.add_mul_div_right offset p (by omega),
    Nat.div_eq_of_lt h, Nat.zero_add]

private theorem pack_mod (p stride offset : Nat) (h : offset < stride) :
    (p*stride+offset)%stride = offset := by
  rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt h]

private theorem exact_div (n d : Nat) (h : n%d = 0) : d*(n/d) = n := by
  simpa only [h, Nat.add_zero] using Nat.div_add_mod n d

private theorem block_index (n d i : Nat) (hd : n%d = 0) (hpos : 0 < d) (hi : i < n) :
    i/d < n/d := by
  apply (Nat.div_lt_iff_lt_mul hpos).2
  simpa only [Nat.mul_comm (n/d) d, exact_div n d hd] using hi

private theorem rowmajor_bound (rows stride r offset width : Nat)
    (hr : r < rows) (hc : offset+width ≤ stride) :
    r*stride+offset+width ≤ rows*stride := by
  have h : r*stride+offset+width ≤ (r+1)*stride := by
    rw [Nat.add_one_mul]
    omega
  exact Nat.le_trans h (Nat.mul_le_mul_right stride (by omega))

private theorem tile_bound (extent tile block offset width : Nat)
    (hb : block < extent/tile) (ho : offset+width ≤ tile) :
    tile*block+offset+width ≤ extent := by
  have h := rowmajor_bound (extent/tile) tile block offset width hb ho
  rw [Nat.mul_comm block tile, Nat.mul_comm (extent/tile) tile] at h
  have hd := Nat.div_add_mod extent tile
  omega

private theorem rowmajor_injective (r r' stride c c' : Nat)
    (hc : c < stride) (hc' : c' < stride)
    (he : r*stride+c = r'*stride+c') : r = r' ∧ c = c' := by
  have hr := congrArg (fun x : Nat => x/stride) he
  dsimp only at hr
  rw [pack_div r stride c hc, pack_div r' stride c' hc'] at hr
  have hn := congrArg (fun x : Nat => x%stride) he
  dsimp only at hn
  rw [pack_mod r stride c hc, pack_mod r' stride c' hc'] at hn
  exact ⟨hr, hn⟩

private theorem output_bounds (M N waves columns bx by_ w l j c : Nat)
    (hbx : bx < N/(16*columns)) (hby : by_ < M/(16*waves))
    (hw : w < waves) (hl : l < 64) (hj : j < 4) (hc : c < columns) :
    16*waves*by_ + row w l j < M ∧ 16*columns*bx + col l c < N := by
  have h := local_bounds w l j c waves columns hw hl hj hc
  have hr := tile_bound M (16*waves) by_ (row w l j) 1 hby (by omega)
  have hn := tile_bound N (16*columns) bx (col l c) 1 hbx (by omega)
  constructor <;> omega

def aGlobal (K waves by_ q t : Nat) : Nat :=
  2*((16*waves*by_ + t/4)*K + 32*q + 8*(t%4))
def wGlobal (K columns bx c q l : Nat) : Nat :=
  2*((16*columns*bx + 16*c + l/4)*K + 32*q + 8*(l%4))
def cStore (N waves columns bx by_ w l j c : Nat) : Nat :=
  2*((16*waves*by_ + row w l j)*N + 16*columns*bx + col l c)

theorem a_global_vectors (M K waves by_ q t : Nat) (hk : K%32 = 0)
    (hby : by_ < M/(16*waves)) (hq : q < K/32) (ht : t < 64*waves) :
    aGlobal K waves by_ q t + 16 ≤ 2*M*K ∧ aGlobal K waves by_ q t % 16 = 0 := by
  have ar := tile_bound M (16*waves) by_ (t/4) 1 hby (by omega)
  have ak := tile_bound K 32 q (8*(t%4)) 8 hq (by omega)
  have ab := rowmajor_bound M K (16*waves*by_+t/4) (32*q+8*(t%4)) 8 (by omega) ak
  have hk16 : K%16 = 0 := by omega
  constructor
  · unfold aGlobal; simp only [Nat.mul_assoc] at ab ⊢; omega
  · simp [aGlobal, Nat.mul_add, ← Nat.mul_assoc, Nat.add_mod, Nat.mul_mod, hk16]

theorem vector_ownership (M K waves : Nat) (hw : 0 < waves)
    (hm : M%(16*waves) = 0) (hk : K%32 = 0) :
    (∀ b b' : Fin (M/(16*waves)), ∀ q q' : Fin (K/32), ∀ t t' : Fin (64*waves),
      aGlobal K waves b q t = aGlobal K waves b' q' t' → b = b' ∧ q = q' ∧ t = t') ∧
    (∀ m : Fin M, ∀ k : Fin K, ∃ b q t e : Nat,
      b < M/(16*waves) ∧ q < K/32 ∧ t < 64*waves ∧ e < 8 ∧
      aGlobal K waves b q t + 2*e = 2*(m.val*K+k.val)) := by
  constructor
  · intro b b' q q' t t' heq
    have a := tile_bound K 32 q (8*(t.val%4)) 8 q.isLt (by omega)
    have a' := tile_bound K 32 q' (8*(t'.val%4)) 8 q'.isLt (by omega)
    unfold aGlobal at heq
    have ht := t.isLt; have ht' := t'.isLt
    have pair := rowmajor_injective (16*waves*b.val+t.val/4) (16*waves*b'.val+t'.val/4) K
      (32*q.val+8*(t.val%4)) (32*q'.val+8*(t'.val%4)) (by omega) (by omega)
      (by simpa only [Nat.add_assoc] using Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2) heq)
    have br := rowmajor_injective b.val b'.val (16*waves) (t.val/4) (t'.val/4) (by omega) (by omega)
      (by simpa only [Nat.mul_comm] using pair.1)
    have qr := rowmajor_injective q.val q'.val 32 (8*(t.val%4)) (8*(t'.val%4)) (by omega) (by omega)
      (by simpa only [Nat.mul_comm] using pair.2)
    exact ⟨Fin.ext br.1, Fin.ext qr.1, Fin.ext (by have h := br.2; have h' := qr.2; omega)⟩
  · intro m k
    have hp : 0 < 16*waves := by omega
    have hr := Nat.mod_lt m.val hp
    let t := 4*(m.val%(16*waves)) + (k.val%32)/8
    have hrow : 16*waves*(m.val/(16*waves)) + t/4 = m.val := by
      have h := Nat.div_add_mod m.val (16*waves)
      dsimp [t]; omega
    have hcol : 32*(k.val/32)+8*(t%4)+k.val%8 = k.val := by dsimp [t]; omega
    refine ⟨m.val/(16*waves), k.val/32, t, k.val%8,
      block_index M (16*waves) m hm hp m.isLt, block_index K 32 k hk (by decide) k.isLt,
      (by dsimp [t]; omega), (by omega), ?_⟩
    unfold aGlobal
    rw [hrow]
    simp only [Nat.mul_add]
    omega

theorem static_global_vectors (M N K waves columns bx by_ q t l w c j : Nat)
    (hs : staticShape M N K waves columns)
    (hbx : bx < N/(16*columns)) (hby : by_ < M/(16*waves)) (hq : q < K/32)
    (ht : t < 64*waves) (hl : l < 64) (hw : w < waves) (hc : c < columns) (hj : j < 4) :
    aGlobal K waves by_ q t + 16 ≤ 2*M*K ∧ aGlobal K waves by_ q t % 16 = 0 ∧
    wGlobal K columns bx c q l + 16 ≤ 2*N*K ∧ wGlobal K columns bx c q l % 16 = 0 ∧
    cStore N waves columns bx by_ w l j c + 2 ≤ 2*M*N ∧ cStore N waves columns bx by_ w l j c % 2 = 0 ∧
    2*M*K < 2^32 ∧ 2*N*K < 2^32 ∧ 2*M*N < 2^32 := by
  rcases hs with ⟨_, _, _, _, _, _, _, hk, ha, hb, hcbytes⟩
  have av := a_global_vectors M K waves by_ q t hk hby hq ht
  have br := tile_bound N (16*columns) bx (16*c+l/4) 1 hbx (by omega)
  have bk := tile_bound K 32 q (8*(l%4)) 8 hq (by omega)
  have co := output_bounds M N waves columns bx by_ w l j c hbx hby hw hl hj hc
  have bb := rowmajor_bound N K (16*columns*bx+16*c+l/4) (32*q+8*(l%4)) 8 (by omega) bk
  have cb := rowmajor_bound M N (16*waves*by_+row w l j) (16*columns*bx+col l c) 1 co.1 (by omega)
  simp only [Nat.mul_assoc] at bb cb
  have hk16 : K%16 = 0 := by omega
  refine ⟨av.1, av.2, ?_, ?_, ?_, ?_, ha, hb, hcbytes⟩
  · unfold wGlobal; simp only [Nat.mul_assoc]; omega
  · simp [wGlobal, Nat.mul_add, ← Nat.mul_assoc, Nat.add_mod, Nat.mul_mod, hk16]
  · unfold cStore; simp only [Nat.mul_assoc]; omega
  · simp [cStore]

-- Quotient/remainder cover each step once, independently of shape or part count.
theorem partition_index (steps parts p q : Nat)
    (hd : steps%parts = 0) (hpp : p < parts) (hq : q < steps/parts) :
    p*(steps/parts)+q < steps ∧ (p*(steps/parts)+q)/(steps/parts) = p ∧
    (p*(steps/parts)+q)%(steps/parts) = q := by
  have he := exact_div steps parts hd
  have hc : 0 < steps/parts := by omega
  have hv := pack_div p (steps/parts) q hq
  refine ⟨?_, hv, pack_mod p (steps/parts) q hq⟩
  have hbound : (p*(steps/parts)+q)/(steps/parts) < parts := by simpa only [hv] using hpp
  have h := (Nat.div_lt_iff_lt_mul hc).1 hbound
  simpa only [he] using h

theorem partition_coverage (steps parts q : Nat)
    (hd : steps%parts = 0) (hq : q < steps) :
    q/(steps/parts) < parts ∧ q%(steps/parts) < steps/parts ∧
    (q/(steps/parts))*(steps/parts)+q%(steps/parts) = q := by
  have he := exact_div steps parts hd
  have hc : 0 < steps/parts := by
    by_cases hz : steps/parts = 0
    · rw [hz, Nat.mul_zero] at he
      omega
    · exact Nat.pos_of_ne_zero hz
  refine ⟨(Nat.div_lt_iff_lt_mul hc).2 ?_, Nat.mod_lt q hc, ?_⟩
  · simpa only [he] using hq
  · simpa only [Nat.mul_comm] using Nat.div_add_mod q (steps/parts)

-- Row-major injectivity composes tile ownership with the workgroup grid.
theorem global_output_injective
    (M N K waves columns bx by_ t c j bx' by' t' c' j' : Nat)
    (_hs : staticShape M N K waves columns)
    (hbx : bx < N/(16*columns)) (hby : by_ < M/(16*waves))
    (ht : t < 64*waves) (hc : c < columns) (hj : j < 4)
    (hbx' : bx' < N/(16*columns)) (hby' : by' < M/(16*waves))
    (ht' : t' < 64*waves) (hc' : c' < columns) (hj' : j' < 4)
    (heq : cStore N waves columns bx by_ (t/64) (t%64) j c =
      cStore N waves columns bx' by' (t'/64) (t'%64) j' c') :
    bx = bx' ∧ by_ = by' ∧ t = t' ∧ c = c' ∧ j = j' := by
  have a := output_bounds M N waves columns bx by_ (t/64) (t%64) j c hbx hby (by omega) (by omega) hj hc
  have b := output_bounds M N waves columns bx' by' (t'/64) (t'%64) j' c' hbx' hby' (by omega) (by omega) hj' hc'
  have la := local_bounds (t/64) (t%64) j c waves columns (by omega) (by omega) hj hc
  have lb := local_bounds (t'/64) (t'%64) j' c' waves columns (by omega) (by omega) hj' hc'
  unfold cStore at heq
  have he := Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2) heq
  have pair := rowmajor_injective _ _ N _ _ a.2 b.2 (by simpa only [Nat.add_assoc] using he)
  have rows := rowmajor_injective by_ by' (16*waves) _ _ la.1 lb.1 (by simpa only [Nat.mul_comm] using pair.1)
  have cols := rowmajor_injective bx bx' (16*columns) _ _ la.2 lb.2 (by simpa only [Nat.mul_comm] using pair.2)
  have owners := ownership_injective (t/64) (t%64) j c (t'/64) (t'%64) j' c'
    (by omega) hj (by omega) hj' rows.2 cols.2
  have hw := owners.1
  have hl := owners.2.1
  exact ⟨cols.1, rows.1, (by omega), owners.2.2.2, owners.2.2.1⟩

-- Division selects a tile; quotient/remainder select its owner.
theorem global_output_coverage (M N K waves columns m n : Nat)
    (hs : staticShape M N K waves columns) (hm : m < M) (hn : n < N) :
    ∃ bx by_ t c j : Nat,
      bx < N/(16*columns) ∧ by_ < M/(16*waves) ∧ t < 64*waves ∧ c < columns ∧ j < 4 ∧
      cStore N waves columns bx by_ (t/64) (t%64) j c = 2*(m*N+n) := by
  rcases hs with ⟨_, _, _, hwaves, hcols, hmdiv, hndiv, _, _, _, _⟩
  have hrpos : 0 < 16*waves := Nat.mul_pos (by decide) hwaves
  have htpos : 0 < 16*columns := Nat.mul_pos (by decide) hcols
  have hby := block_index M (16*waves) m hmdiv hrpos hm
  have hbx := block_index N (16*columns) n hndiv htpos hn
  let lm := m%(16*waves)
  let ln := n%(16*columns)
  have hmLocal : lm < 16*waves := Nat.mod_lt m hrpos
  let t := 64*(lm/16) + 16*((lm/4)%4) + ln%16
  let c := ln/16
  let j := lm%4
  have ht : t < 64*waves := by dsimp [t]; omega
  have hc : c < columns := by
    have h := Nat.mod_lt n htpos
    dsimp [c, ln]
    omega
  have hr : row (t/64) (t%64) j = lm := by
    dsimp [row, t, j]
    omega
  have hm' : 16*waves*(m/(16*waves)) + row (t/64) (t%64) j = m := by
    rw [hr]
    exact Nat.div_add_mod m (16*waves)
  have hl : col (t%64) c = ln := by
    dsimp [col, t, c]
    omega
  have hn' : 16*columns*(n/(16*columns)) + col (t%64) c = n := by
    rw [hl]
    exact Nat.div_add_mod n (16*columns)
  refine ⟨n/(16*columns), m/(16*waves), t, c, j, hbx, hby, ht, hc, (by dsimp [j]; omega), ?_⟩
  unfold cStore
  rw [hm']
  simp only [Nat.add_assoc, hn']

-- Whole-vector storage placement, independent of workload or permutation choice.
def Storage {α : Type u} [DecidableEq α]
    (P R width extent : Nat) (writeOffset readOffset : Nat → Nat)
    (produced expected : Nat → α) : Prop :=
  0 < width ∧
  (∀ p : Fin P, writeOffset p.val % width = 0 ∧ writeOffset p.val + width ≤ extent) ∧
  (∀ p q : Fin P, p ≠ q →
    writeOffset p.val + width ≤ writeOffset q.val ∨ writeOffset q.val + width ≤ writeOffset p.val) ∧
  (∀ r : Fin R, ∃ p : Fin P,
    readOffset r.val = writeOffset p.val ∧ expected r.val = produced p.val)

instance {α : Type u} [DecidableEq α] (P R width extent : Nat)
    (writeOffset readOffset : Nat → Nat) (produced expected : Nat → α) :
    Decidable (Storage P R width extent writeOffset readOffset produced expected) := by
  unfold Storage
  infer_instance

theorem storage_read_bounds {α : Type u} [DecidableEq α]
    {P R width extent : Nat} {writeOffset readOffset : Nat → Nat} {produced expected : Nat → α}
    (h : Storage P R width extent writeOffset readOffset produced expected) (r : Fin R) :
    readOffset r.val % width = 0 ∧ readOffset r.val + width ≤ extent := by
  obtain ⟨p, hp, _⟩ := h.2.2.2 r
  rw [hp]
  exact h.2.1 p

#print axioms a_global_vectors
#print axioms vector_ownership
#print axioms storage_read_bounds
#print axioms global_output_injective
#print axioms global_output_coverage
#print axioms partition_index
#print axioms partition_coverage
#print axioms local_bounds
#print axioms ownership_injective
#print axioms static_global_vectors
end Layout
