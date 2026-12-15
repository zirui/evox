import RocmLeanVerify

open RocmLeanVerify

-- Exact gfx950 forms admitted in this basic block. No control-flow recovery.
def copyWait : Nat → Option (Event Bool)
  | 0xbf8c0f70 => some (.waitZero true)  -- vmcnt(0)
  | 0xbf8cc07f => some (.waitZero false) -- lgkmcnt(0)
  | 0xbf800000 => some .other           -- s_nop 0
  | _ => none

-- The x4 load defines v[4:7], the x4 store consumes it, and neither scalar
-- operation nor the v[0:1] pointer increment overwrites that register tuple.
-- The two wait slots can include one redundant wait or a non-VM operation.
def copyEvents : List Nat → Option (List (Event Bool))
  | [0xdc5c8000, 0x047f0000, 0x8100c100, a, b, 0xd2080000, 0x03010100,
     0xbf068000, 0xdc7c8000, 0x007f0402] => do
    return [.issue true, .other, ← copyWait a, ← copyWait b, .other, .other, .issue true]
  | _ => none
