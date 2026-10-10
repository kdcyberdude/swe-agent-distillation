"""Source-only scalar and geometry proof; never imports a tensor framework."""
import ast
import hashlib
import json
import pathlib
import struct
import time

H = pathlib.Path(__file__).resolve().parent
SOURCES = {
    "local": ("sft31-current-attention-centered-BF16-resume-20261010-candidate-v1.py",
              "f72d4a29b4ef44c242e489b480a03e33b41d4a035b2fefe1b4fa296426f29e7a", 2, 256),
    "global": ("sft31-current-attention-centered-BF16-global-resume-20261010-candidate-v1.py",
               "66c6a508fc2287390a1063c6da097b294feb8003294fafa560c73b7d90639dfa", 8, 512),
}
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]
def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffffffff
    return struct.unpack("<f", struct.pack("<I", bits & 0xffff0000))[0]
def pack(x):
    high = bf16(x)
    return high, bf16(f32(f32(x) - high))
def run():
    started = time.monotonic()
    checks = 0
    def check(condition, label):
        nonlocal checks
        if not condition:
            raise AssertionError(label)
        checks += 1
    samples = [0.0, -0.0, 1.0, -1.0, 1.00390625, 1.01171875,
               0.000001, -0.000001, 1e-30, -1e-30, 3e-39, -3e-39]
    check(pack(1.00390625)[0] == 1.0, "nearest-even BF16 midpoint")
    check(pack(1.01171875)[0] == 1.015625, "odd midpoint rounds to even")
    grid = [samples[:6], samples[6:]]
    before = [[pack(x) for x in row] for row in grid]
    transpose_before = [list(x) for x in zip(*before)]
    transpose_after = [[pack(x) for x in row] for row in zip(*grid)]
    check(transpose_before == transpose_after,
          "pointwise pack commutes with an exact transpose/permutation")
    # This is a scalar identity check, not a Torch/Triton reduction oracle.
    tiny_ds = f32(1e-20)
    check(tiny_ds != 0 and pack(tiny_ds)[0] != 0,
          "no hand-written near-zero repair")
    rows = {}
    for kind, (name, pin, group, dim) in SOURCES.items():
        path = H / name
        raw = path.read_bytes()
        check(len(raw) < 32768 and hashlib.sha256(raw).hexdigest() == pin,
              kind + " exact frozen source")
        source = raw.decode()
        tree = ast.parse(source)
        selected = [n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name in
                    ("blocks", "allowed", "valid_count")]
        check(len(selected) == 3, kind + " scalar source extraction")
        namespace = {}
        exec(compile(ast.Module(body=selected, type_ignores=[]),
                     str(path), "exec"), namespace)
        blocks = namespace["blocks"]()
        check(blocks == ([(0,1024,0),(1024,1924,1)] if kind == "local"
                         else [(0,1024,0),(1024,1924,0)]),
              kind + " original outer chunks")
        for query in (0,1,1023,1024,1923):
            expected = min(query + 1,1024) if kind == "local" else query + 1
            check(namespace["valid_count"](query) == expected,
                  kind + " absolute mask count " + str(query))
        check(namespace["valid_count"](0) == 1, kind + " exact one-key row")
        for start,end,kstart in blocks:
            low = max(0,start-1023) if kind == "local" else 0
            check(kstart == low and start < end <= 1924,
                  kind + " all valid keys covered by block")
        for seam in (
            "high = a.to(torch.bfloat16)",
            "low = (a-high.float()).to(torch.bfloat16)",
            "delta = (p*dp).sum(dim=-1,keepdim=True)",
            "ds = p*(dp-delta)",
            "ds[:,0,:] = 0",
            "for h in range(" + str(group) + "):",
            "pk = dual(ds[h].transpose(0,1),qheads[h],",
            "pv = dual(p[h].transpose(0,1),inheads[h],",
            "dk[0,head//" + str(group) + ",kstart:end].add_(groupk)",
        ):
            check(source.count(seam) == 1, kind + " exact retained seam " + seam)
        group_calls = len(blocks) * (32 // group)
        elements = sum(group * (end-start) * (end-kstart)
                       for start,end,kstart in blocks)
        all_head_elements = elements * (32 // group)
        largest = max(group * (end-start) * (end-kstart)
                      for start,end,kstart in blocks)
        fw_mm = group_calls * 3
        bw_mm = group_calls * (4 + 4*group)
        check((fw_mm,bw_mm) == ((96,384) if kind == "local" else (24,288)),
              kind + " unchanged tensor-core product count")
        rows[kind] = {
            "source_pin": {"path":str(path),"bytes":len(raw),"sha256":pin},
            "GQA_group":group,"D":dim,"blocks":blocks,
            "FW_mm":fw_mm,"BW_mm":bw_mm,"full_operation_mm":fw_mm+bw_mm,
            "FW_original_pack_calls":group_calls,
            "BW_original_pack_calls":group_calls*(1+2*group),
            "BW_reused_group_pack_calls":group_calls*2,
            "original_BW_packed_FP32_elements":3*all_head_elements,
            "reused_BW_packed_FP32_elements":2*all_head_elements,
            "eliminated_duplicate_DS_pack_elements":all_head_elements,
            "eliminated_BF16_pack_output_bytes_source_only":4*all_head_elements,
            "largest_group_FP32_plane_bytes":4*largest,
            "four_retained_BF16_group_planes_bytes_conservative":8*largest,
            "largest_delta_bytes":max(4*group*(e-s) for s,e,k in blocks),
            "allocated_traffic_or_peak_measured":False,
        }
    return {"schema":"centered-row-pack-source-scalar-proof-v1",
            "passed":True,"checks":checks,"seconds":time.monotonic()-started,
            "framework_imports":0,"tensor_payload_reads":0,"GPU_calls":0,
            "compile_scope":"Python AST scalar functions only; no device compile",
            "scope":"Geometry and scalar identities only; no kernel, runtime layout or numerical screen qualification.",
            "geometry":rows}
if __name__ == "__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
