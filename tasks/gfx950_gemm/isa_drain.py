"""Assemble and certify a sealed gfx950 VM-drain edit; no dispatch here."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
from struct import unpack
import subprocess

from elftools.elf.elffile import ELFFile

from judge import audit_axioms, digest, save


PINNED_LEAN = "8fadc3ed92cc9decb94c96ee9c0876e91e03a3a5e69138f32114f02789e2766c"
VM, NOP = 0xbf8c0f70, 0xbf800000


def site(raw, entry, offset):
    elf = ELFFile(io.BytesIO(raw))
    if (raw[:9] != b"\x7fELF\x02\x01\x01\x40\x04" or elf["e_type"]!="ET_DYN"
            or elf["e_machine"]!="EM_AMDGPU" or elf["e_flags"]!=0x54f
            or any(s["sh_type"] in ("SHT_REL","SHT_RELA") for s in elf.iter_sections())):
        raise ValueError("unsupported: not a sealed gfx950 code object")
    table=elf.get_section_by_name(".dynsym")
    symbols=table.get_symbol_by_name(entry) if table is not None else None
    if not symbols or len(symbols)!=1 or symbols[0]["st_info"]["type"]!="STT_FUNC":
        raise ValueError(f"unsupported: no unique function {entry}")
    start,size=(symbols[0][k] for k in ("st_value","st_size"))
    pc=start+offset
    segments=[s for s in elf.iter_segments() if s["p_type"]=="PT_LOAD" and s["p_flags"]==5
              and s["p_vaddr"]<=pc and pc+8<=s["p_vaddr"]+s["p_filesz"]]
    if offset<0 or offset+8>size or pc%4 or len(segments)!=1:
        raise ValueError("unsupported: editor window outside the aligned entry")
    pos=segments[0]["p_offset"]+pc-segments[0]["p_vaddr"]
    if not 0<=pos<=len(raw)-8:
        raise ValueError("unsupported: truncated entry")
    return pc,pos


def verify_seal(base, candidate, entry, offset):
    pc,pos=site(base,entry,offset)
    if (len(base)!=len(candidate) or base[:pos]!=candidate[:pos] or base[pos+8:]!=candidate[pos+8:]
            or unpack("<2I",base[pos:pos+8])!=(VM,VM)):
        raise ValueError("refuted: parent pair or sealed bytes differ")
    words=unpack("<2I",candidate[pos:pos+8])
    if words[1]!=VM or words[0] not in (VM,NOP):
        raise ValueError("refuted: slot 1 must drain VM even when control enters there; slot 0 may only drain VM or nop")
    return pc,words


def approved_isa(parent, evidence, expected):
    """Check trusted judge evidence against a separately frozen ISA site."""
    certificate=evidence/"certificate.json"
    record=json.loads(certificate.read_text())
    base=parent.read_bytes()
    if (any(record.get(key)!=expected[key] for key in ("parent_sha256","entry","offset"))
            or sha256(base).hexdigest()!=expected["parent_sha256"]):
        raise ValueError("ISA certificate does not match the frozen edit site")
    required={"kernel.hsaco","region.s","Bound.lean","Bound.olean","Bound.log","DrainPair.lean"}
    hashes=record["sha256"]
    if (record.get("status")!="Proved" or record.get("machine_verified") is not False
            or record.get("lean_sha256")!=PINNED_LEAN or not required<=hashes.keys()
            or any(Path(name).name!=name or digest(evidence/name)!=expected for name,expected in hashes.items())):
        raise ValueError("unbound ISA certificate")
    if digest(evidence/"DrainPair.lean")!=digest(Path(__file__).with_name("DrainPair.lean")):
        raise ValueError("certificate semantics differ from the reviewed model")
    binary=evidence/"kernel.hsaco"
    pc,_=verify_seal(base,binary.read_bytes(),expected["entry"],expected["offset"])
    if pc!=record["pc"] or audit_axioms(evidence/"Bound.log","Bound",("ready",))!=record["axioms"]:
        raise ValueError("certificate PC or axiom audit differs")
    return binary,digest(certificate)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("assembly",type=Path,help="two instruction lines, no operands outside the closed drain grammar")
    p.add_argument("output",type=Path)
    p.add_argument("--parent-sha256",required=True)
    p.add_argument("--offset",required=True,type=lambda x:int(x,0))
    p.add_argument("--entry",default="heir_gemm")
    p.add_argument("--lean",type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir()
    lean=args.lean.resolve(strict=True)
    base=args.parent.read_bytes()
    if digest(lean)!=PINNED_LEAN or sha256(base).hexdigest()!=args.parent_sha256:
        raise RuntimeError("toolchain or trusted parent identity mismatch")
    _,pos=site(base,args.entry,args.offset)
    source=args.assembly.read_text()
    lines=source.splitlines()
    if len(lines)!=2 or any(s not in {"s_waitcnt vmcnt(0)","s_waitcnt lgkmcnt(0)","s_nop 0"} for s in lines):
        p.exit(20,"unsupported: editor admits two literal wait/nop instructions only\n")
    fragment=out/"region.s"
    fragment.write_text(source)
    obj=out/"region.o"
    with (out/"assemble.log").open("w") as log:
        subprocess.run(["llvm-mc","--triple=amdgcn-amd-amdhsa","--mcpu=gfx950","--filetype=obj",
                        str(fragment),"-o",str(obj)],stdout=log,stderr=subprocess.STDOUT,timeout=30,check=True)
    with obj.open("rb") as stream:
        words=ELFFile(stream).get_section_by_name(".text").data()
    if len(words)!=8:
        raise RuntimeError("assembler did not emit exactly two words")
    binary=out/"kernel.hsaco"
    binary.write_bytes(base[:pos]+words+base[pos+8:])
    try:
        pc,decoded=verify_seal(base,binary.read_bytes(),args.entry,args.offset)
    except ValueError as exc:
        p.exit(21,str(exc)+"\n")

    shutil.copyfile(Path(__file__).with_name("DrainPair.lean"),out/"DrainPair.lean")
    proof="coalesce" if decoded[0]==NOP else "unchanged"
    (out/"Bound.lean").write_text(f"""import DrainPair
namespace Bound

theorem ready : DrainPair.Preserved [{VM}, {VM}] [{decoded[0]}, {decoded[1]}] := DrainPair.{proof}
end Bound
#print axioms Bound.ready
""")
    env={k:v for k,v in os.environ.items() if k not in {"LEAN_SYSROOT","LEAN_SRC_PATH"}}
    env["LEAN_PATH"]=str(out)
    for mod in ("DrainPair","Bound"):
        with (out/(mod+".log")).open("w") as log:
            subprocess.run([str(lean),"-j1","-M2048","-DwarningAsError=true","-o",mod+".olean",mod+".lean"],
                           cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
    axioms=audit_axioms(out/"Bound.log","Bound",("ready",))
    hashes={f.name:digest(f) for f in sorted(out.iterdir()) if f.is_file()}
    save(out/"certificate.json",{"status":"Proved","scope":"VM zero-drain at either entry into the two-slot fragment under its ISA semantics; sealed outside bytes, not full-kernel verification",
        "parent_sha256":args.parent_sha256,"entry":args.entry,"offset":args.offset,"pc":pc,
        "machine_verified":False,"lean_sha256":PINNED_LEAN,"axioms":axioms,"sha256":hashes})


if __name__ == "__main__":
    main()
