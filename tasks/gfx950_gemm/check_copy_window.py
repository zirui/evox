"""Replay a scoped Lean certificate on a gfx950 copy ELF; never dispatch it."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

from elftools.elf.elffile import ELFFile

from judge import audit_axioms, digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("elf", type=Path)
    cli.add_argument("output", type=Path, help="new evidence directory")
    cli.add_argument("--lean", type=Path, required=True)
    cli.add_argument("--verifier", type=Path, required=True, help="rocm-lean-verify checkout")
    cli.add_argument("--offset", type=lambda s: int(s, 0), required=True, help="reviewed byte offset from entry")
    args = cli.parse_args()
    lean = args.lean.resolve(strict=True)
    if digest(lean) != "8fadc3ed92cc9decb94c96ee9c0876e91e03a3a5e69138f32114f02789e2766c":
        cli.error("expected the pinned Linux x86-64 Lean 4.24.0 binary")

    out = args.output.resolve()
    out.mkdir()
    (out / "RocmLeanVerify").mkdir()
    models = {
        "RocmLeanVerify.lean": "a6b9eaf93f596a2bd9d427740abec5d40c9f210bc93e80ea7b1d97e67a4d0bcf",
        "RocmLeanVerify/Gfx950.lean": "4e91a901d57eeda27ca5a785d9776edaf4e29b924dfe580bee9e348ba04d174e",
    }
    for name, expected in models.items():
        shutil.copyfile(args.verifier / name, out / name)
        if digest(out / name) != expected:
            cli.error(f"expected {name} from b2bf58e62ee286857ffc81200fb06f4730c83e35")
    slice_model = out / "CopyWindow.lean"
    shutil.copyfile(Path(__file__).with_name(slice_model.name), slice_model)
    binary = out / "kernel.hsaco"
    shutil.copyfile(args.elf, binary)
    raw = binary.read_bytes()
    elf = ELFFile(io.BytesIO(raw))
    if (raw[:9] != b"\x7fELF\x02\x01\x01\x40\x04" or elf["e_type"] != "ET_DYN"
            or elf["e_machine"] != "EM_AMDGPU" or elf["e_flags"] != 0x54f
            or any(s["sh_type"] in ("SHT_REL", "SHT_RELA") for s in elf.iter_sections())):
        cli.exit(20, "unsupported: expected a linked gfx950 AMDHSA v6 object without relocations\n")
    entry = "heir_gemm"
    symtab = elf.get_section_by_name(".dynsym")
    loaded = []
    for name, kind, flags in ((entry, "STT_FUNC", 5), (entry + ".kd", "STT_OBJECT", 4)):
        symbols = (symtab.get_symbol_by_name(name) or []) if symtab is not None else []
        if len(symbols) != 1 or symbols[0]["st_info"]["type"] != kind:
            cli.exit(20, f"unsupported: {name} symbol\n")
        start, size = (symbols[0][key] for key in ("st_value", "st_size"))
        segments = [s for s in elf.iter_segments() if s["p_type"] == "PT_LOAD"
                    and s["p_vaddr"] <= start < start + size <= s["p_vaddr"] + s["p_filesz"]]
        if len(segments) != 1 or segments[0]["p_flags"] != flags:
            cli.exit(20, f"unsupported: {name} load segment\n")
        segment = segments[0]
        pos = segment["p_offset"] + start - segment["p_vaddr"]
        if pos + size > len(raw):
            cli.exit(20, f"unsupported: truncated {name}\n")
        loaded.append((start, raw[pos:pos + size]))
    (pc, text), (descriptor, kd) = loaded
    offset, width = args.offset, 40
    if len(kd) != 64 or descriptor + struct.unpack_from("<q", kd, 16)[0] != pc:
        cli.exit(20, "unsupported: descriptor entry does not resolve to the code symbol\n")
    if not 0 <= offset <= len(text) - width or (pc + offset) % 4:
        cli.exit(20, "unsupported: window is outside the entry or unaligned\n")
    words = struct.unpack_from("<10I", text, offset)
    instance = out / "Instance.lean"
    instance.write_text(f"""import CopyWindow
open RocmLeanVerify
namespace CopySlice

def words : List Nat := [{', '.join(map(hex, words))}]
def events : List (Event Bool) := (copyEvents words).getD []

def main : IO UInt32 := do
  if (copyEvents words).isNone then
    IO.eprintln "unsupported: instruction window"
    return 20
  if ¬ Ready events 0 6 then
    IO.eprintln "refuted: supported window has no intervening VM zero drain"
    return 21
  return 0
end CopySlice

def main := CopySlice.main
""")
    certificate = out / "Certificate.lean"
    certificate.write_text("""import Instance
open RocmLeanVerify
namespace CopySlice

theorem decoded : copyEvents words = some events := by decide +kernel
theorem ready : Ready events 0 6 := by decide +kernel
theorem order {Wave : Type} (e : Execution Wave events) (w : Wave) :
    e.complete w 0 < e.issue w 6 := ready_before_consume e ready w
end CopySlice
#print axioms CopySlice.decoded
#print axioms CopySlice.ready
#print axioms CopySlice.order
""")
    env = {k: v for k, v in os.environ.items() if k not in {"LEAN_SYSROOT", "LEAN_SRC_PATH"}}
    env["LEAN_PATH"] = str(out)
    for stem in ("RocmLeanVerify/Gfx950", "RocmLeanVerify", "CopyWindow", "Instance-run", "Instance", "Certificate"):
        diagnostic = stem == "Instance-run"
        stem = "Instance" if diagnostic else stem
        log_path = out / f"{stem}{'-run' if diagnostic else ''}.log"
        flags = ["--run"] if diagnostic else ["-o", f"{stem}.olean"]
        with log_path.open("w") as log:
            result = subprocess.run([str(lean), "-j1", "-M2048", "-DwarningAsError=true",
                                     *flags, f"{stem}.lean"], cwd=out, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120, check=False)
        if result.returncode:
            cli.exit(result.returncode, f"no certificate; see {log_path}\n")
    axioms = audit_axioms(out / "Certificate.log", "CopySlice", ("decoded", "ready", "order"))
    evidence = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "proof.json").write_text(json.dumps({
        "status": "Proved", "claim": "under the modeled execution, this vector load completes before the consuming store is issued",
        "scope": "one straight-line window assuming entry at its first instruction, in-wave order, and gfx950 VM zero-drain semantics; not whole-kernel verification",
        "entry": entry, "entry_pc": pc, "start_pc": pc + offset, "end_pc_exclusive": pc + offset + width,
        "lean_binary_sha256": digest(lean), "checker_sha256": digest(Path(__file__)), "axioms": axioms,
        "sha256": evidence,
    }, indent=2) + "\n")
    print(out / "proof.json")


if __name__ == "__main__":
    main()
