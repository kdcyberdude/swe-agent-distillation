"""Held combined Adam1 reader: checked GF inverse, P2 ledger, early finite gate."""
import ast
import hashlib
from pathlib import Path
import types

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-fused-pack-combined-resume-20261010-"
GF = "sft31-current-attention-fused-pack-training-resume-20261010-"
P2 = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
GF_READER = H / (GF + "learner-runtime-readout-v1.py")
GF_SHA = "d346f0734429a5ee7144d4fa912cb290ecb1883bacb28de758730bea8001665c"
P2_READER = H / (P2 + "actual-readout-v1.py")
P2_SHA = "25945ba2fcae63e17e96f4a2b36a5a67521872cc534a5984a0a1769529f72ef6"
CAP = 3346366464
ROOT_REVIEW = H / (PREFIX + "root-learner-runtime-reader-review-v1.json")
FINITE_GATE = H / (PREFIX + "learner-finite-gate-v1.json")
COST = dict(CPU=46, math_threads=1, RAM_bytes=4*2**30, wall_seconds=90,
    source_phase_seconds=60, source_archive_bytes=128*2**20, max_single_source_bytes=16*2**20,
    metadata_source_bytes=20*2**20, finite_payload_bytes=351104240, report_bytes=2*2**20)


def pinned_source(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest: raise ValueError("Frozen combined reader provider")
    return raw.decode()


def prefetch_layer_binding(base, runtime):
    raw = Path(runtime.helper.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == "validate_layer_stats")
    source = base.replace(ast.get_source_segment(raw, node), [("stats[\"owner_close_stream_sync_calls\"] == 1", "stats[\"owner_close_stream_sync_calls\"] == 3")])
    scope = {**vars(runtime.helper), "CAP": CAP}
    exec(compile(source, __file__ + ":exact_two_slot_layer_inverse", "exec"), scope)
    runtime.CAP = CAP
    runtime.helper.validate_layer_stats = lambda row: base.prefetch_stats(row, scope["validate_layer_stats"])


def required_runtime_pins(review, manifest, meta, plan):
    paths = [H/(PREFIX+"worker-v1.py"), H/(PREFIX+"controller-v1.py"), H/(GF+"installer-v1.py"),
             H/(GF+"candidate-v1.py"), H/(P2+"binding-v1.py"), H/(P2+"candidate-v1.py")]
    require = combined.require
    require(all(manifest["source_sha256"][str(path)] == review["reviewed_source_sha256"][str(path)] for path in paths), "Six actual imported runtime pins in MF")
    helper = review["admission_helper"]
    require(helper["path"] == str(H/(PREFIX+"root-admit-v1.py")) and helper["sha256"] == "7df84e84013f2bbbba47207666077d3adacde46c6c48188242c8a324e4034a52", "Separate CPU-only root helper audit pin")
    meta.read(helper["path"], helper)
    prep = meta.read(H/(PREFIX+"prepare-v1.json"))
    require(all(plan[k] == {**prep[k], "root_admitted": True, "source_review_passed": True} for k in ("fused_attention", "two_buffer_prefetch")), "Both exact reviewed combined switches")
    return True


def combined_receipts(meta, result):
    active = combined.ACTIVE
    raw = [meta.read(active/f"raw-resident-route-rank{rank}.json") for rank in range(6)]
    records = [row["stats"]["two_buffer_prefetch"] for row in raw]
    manual = [meta.read(active/f"centered-attention-update1-backward-rank{rank}.json")["manual_attention_scopes"][0] for rank in range(6)]
    prefetch, packing, joined = [meta.read(active/name) for name in ("all-rank-prefetch-closure.json", "all-rank-fused-pack-closure.json", "all-rank-combined-closure.json")]
    combined.require(all(row["rank"] == rank for rank, row in enumerate(raw)) and all(r["issue_ledger"] == records[0]["issue_ledger"] for r in records)
        and prefetch["passed"] and prefetch["raw_issue_ledger_matches"] and prefetch["records"] == records
        and packing["passed"] and packing["records"] == manual and joined["passed"] and joined["raw_issue_ledger_matches"]
        and joined["prefetch_records"] == records and joined["manual_records"] == manual
        and all(value is False for value in joined["qualification"].values()), "Exact combined controller/all-six disjoint receipt closure")
    summary = meta.read(combined.JOB/"worker/result.json")
    combined.require(summary["forward_P2P_prefetch"] is True and summary["generic_fused_pack_attention"] is True and summary["combined_P2P_fused_pack"] is True, "Actual combined learner variant")
    result.update(combined_order_and_controller_closure_passed=True, P2_runtime_order_all6_passed=True)


def root_review_gate(meta, args):
    combined.require(args.root_review == ROOT_REVIEW and args.leases_released and not FINITE_GATE.exists(), "Exact root review and released leases before any source/payload phase")
    review = meta.read(ROOT_REVIEW)
    combined.require(review["source_review_passed"] is True and review["root_authorized_after_C0"] is True
        and review["leases_released"] is True and review["cost"] == COST and review["reader"]["path"] == str(Path(__file__).resolve()), "Root-reviewed current reader and bounded cost")
    meta.read(__file__, review["reader"])


def render():
    source = pinned_source(GF_READER, GF_SHA)
    seams = [
        ('PREFIX="'+GF+'"', 'PREFIX="'+PREFIX+'"'),
        ('JOB_LABEL="sft31_current_attention_generic_fused_pack_Adam1_resume_20261010_v1"', 'JOB_LABEL="sft31_current_P2P_fused_pack_combined_Adam1_resume_20261010_v1"'),
        ('AP_SHA="5baae1a57a38d289907c38e12da90555de2c17b19fd90e638e634ad9fa760f99"', 'AP_SHA="ac1044adc7388c455e1c82b353818db3d5dea331fbc12f7382af222f8adc742a"'),
        ('MF_SHA="56f483432b6c6139242d62e1e6fe5deb21f040990112594f79a79799d651358c"', 'MF_SHA="85b1ed57cb8212e572d92d501753f95243ee58517630f002d88c896101a47be5"'),
        ('runtime.COST={**runtime.COST,"CPU":45,"wall_seconds":120}', 'runtime.COST={**runtime.COST,"CPU":46,"wall_seconds":90,"metadata_source_bytes":20*2**20}'),
        ('\'"centered_attention","fused_attention"}\'', '\'"centered_attention","fused_attention","two_buffer_prefetch"}\''),
        ('source=base.replace(source,[', 'source=base.replace(source,[(\'and ready["raw_owner_bytes"] == helper.LOCAL\',\'and ready["raw_owner_bytes"] == CAP\'),'),
        ('ALL_LEARNER_HELD', 'ALL_HELD'),
        ('GENERIC_FUSED_PACK_ATTENTION_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD', 'P2P_FUSED_PACK_COMBINED_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'),
        ('CLOSED_GENERIC_FUSED_PACK_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN', 'CLOSED_P2P_FUSED_PACK_COMBINED_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN'),
        ('    runtime.manual_receipt=manual', '    runtime.manual_receipt=manual\n    prefetch_layer_binding(base,runtime)'),
        ('root["source_files"]==508', 'root["source_files"]==537'),
        ('Exact actualGF AP508/MF509 admission', 'Exact actual combined AP537/MF538 admission'),
        ('len(plan["source_sha256"])==508 and len(manifest["source_sha256"])==509', 'len(plan["source_sha256"])==537 and len(manifest["source_sha256"])==538'),
        ('all(manifest["source_sha256"][p]==digest for p,digest in review["reviewed_source_sha256"].items())', 'required_runtime_pins(review,manifest,meta,plan)'),
        ('    require(not any(r["stats"].get("two_buffer_prefetch") for r in [meta.read(ACTIVE/f"raw-resident-route-rank{i}.json") for i in range(6)]),"GF retains synchronous original single-layer raw route")', '    combined_receipts(meta,result)'),
        ('GF_source_and_runtime_closure_passed=not preflight', 'combined_source_and_runtime_closure_passed=not preflight'),
        ('generic_fused_pack_Adam1_source_runtime_metadata_closure_v1', 'combined_P2P_fused_pack_Adam1_source_runtime_metadata_closure_v1'),
        ('generic_fused_pack_Adam1_single_pass_tensor_integrity_v1', 'combined_P2P_fused_pack_Adam1_single_pass_tensor_integrity_v1'),
        ('GF_finite_return_compact_gate_v1', 'combined_P2P_fused_pack_finite_return_compact_gate_v1'),
        ('raw_cap_bytes_per_rank=3045998592', 'raw_cap_bytes_per_rank=3346366464'),
        ('parser.add_argument("--preflight",action="store_true");parser.add_argument("--leases-released",action="store_true")', 'parser.set_defaults(preflight=False);parser.add_argument("--leases-released",action="store_true");parser.add_argument("--root-review",type=Path)'),
        ('os.sched_getaffinity(0)=={45}', 'os.sched_getaffinity(0)=={46}'),
        ('TimeoutError("GF closure120s")));signal.alarm(120)', 'TimeoutError("Combined closure90s")));signal.alarm(90)'),
        ('start=time.monotonic();base,runtime=bind();meta=runtime.Metadata()', 'start=time.monotonic();base,runtime=bind();meta=runtime.Metadata();root_review_gate(meta,args)'),
        ('    compact(FINITE,gate)', '    require(len(json.dumps(gate,separators=(",",":")).encode())<=32*2**10,"Tiny32KiB finite gate")\n    finite_gate_pin=compact(FINITE_GATE,gate)'),
        ('runtime=runtime_pin,finite=finite_pin', 'runtime=runtime_pin,finite=finite_pin,finite_gate=finite_gate_pin')]
    return helpers.replace(source, seams)


helpers = types.ModuleType("frozen_P2_reader_inverse_helpers")
helpers.__file__ = str(P2_READER)
exec(compile(pinned_source(P2_READER, P2_SHA), str(P2_READER), "exec"), helpers.__dict__)
combined = types.ModuleType("private_combined_GF_reader")
combined.__file__ = str(Path(__file__).resolve())
combined.__dict__.update(prefetch_layer_binding=prefetch_layer_binding, required_runtime_pins=required_runtime_pins,
    combined_receipts=combined_receipts, root_review_gate=root_review_gate, FINITE_GATE=FINITE_GATE)
exec(compile(render(), __file__ + ":whole_GF_reader_inverse", "exec"), combined.__dict__)

if __name__ == "__main__": combined.main()
