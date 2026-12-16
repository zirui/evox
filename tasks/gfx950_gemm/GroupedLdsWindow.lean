import Std

namespace GroupedLdsWindow

-- These two blocks are linked by the conditional EXEC-zero edge and by
-- the fallthrough path's unconditional branch after the four B stores.
def stores : List Nat :=
  [0xd9be0000, 0x00003259, 0xbe842000, 0xbf88ffae,
   0xd9be0000, 0x00002e5a, 0xd9be0000, 0x00002a5b,
   0xd9be0000, 0x00003a5c, 0xd9be0000, 0x0000365d, 0xbf82ffa5]

def reads : List Nat :=
  [0x87fe047e, 0xbf8cc07f, 0xbf8a0000,
   0xd9fe0000, 0x0600005e, 0xd9fe0000, 0x0a00005f,
   0xd9fe0000, 0x0e000060, 0xd9fe0000, 0x12000061,
   0xd9fe0000, 0x16000062, 0x32040481, 0xbf8cc07f, 0x810ca00c,
   0xd3b50026, 0x049a1506, 0x86ea6a7e, 0xbf8a0000]

def branchTarget (pc word : Nat) : Int :=
  let imm := word % 65536
  (pc : Int) + 4 + 4 * ((imm : Int) - if imm >= 32768 then 65536 else 0)

-- Only issued writes count (the EXEC-zero path skips B's stores). All
-- participating waves must execute both barriers of this iteration.
structure Epoch (Wave : Type) where
  issued : Wave → Fin 5 → Prop
  writeDone : Wave → Fin 5 → Nat
  publishIn : Wave → Nat
  publishOut : Wave → Nat
  readIssue : Wave → Fin 5 → Nat
  readDone : Wave → Fin 5 → Nat
  mfmaIssue : Wave → Nat
  retireIn : Wave → Nat
  retireOut : Wave → Nat
  nextWrite : Wave → Fin 5 → Nat
  publishDrain : ∀ w j, issued w j → writeDone w j ≤ publishIn w
  publicationBarrier : ∀ u v, publishIn u ≤ publishOut v
  afterPublish : ∀ w j, publishOut w ≤ readIssue w j
  operandsDrained : ∀ w j, readDone w j ≤ mfmaIssue w
  beforeRetire : ∀ w j, readDone w j ≤ retireIn w
  retirementBarrier : ∀ u v, retireIn u ≤ retireOut v
  afterRetire : ∀ w j, retireOut w ≤ nextWrite w j

theorem published (e : Epoch Wave) (p c : Wave) (i j : Fin 5) (active : e.issued p i) :
    e.writeDone p i ≤ e.readIssue c j :=
  Nat.le_trans (e.publishDrain p i active) (Nat.le_trans (e.publicationBarrier p c) (e.afterPublish c j))

theorem ready (e : Epoch Wave) (w : Wave) (j : Fin 5) : e.readDone w j ≤ e.mfmaIssue w :=
  e.operandsDrained w j

theorem retired (e : Epoch Wave) (c p : Wave) (i j : Fin 5) : e.readDone c j ≤ e.nextWrite p i :=
  Nat.le_trans (e.beforeRetire c j) (Nat.le_trans (e.retirementBarrier c p) (e.afterRetire p i))

end GroupedLdsWindow
