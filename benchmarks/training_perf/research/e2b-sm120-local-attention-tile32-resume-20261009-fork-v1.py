# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Text-only private tile fork and complete-storage guards; default off."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"
UPSTREAM = HERE / (PREFIX + "private-v1")
PATCHED = HERE / (PREFIX + "candidate-v1")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def change(text, before, after):
    if text.count(before) != 1 or text.count(after):
        raise ValueError("Private seam is not unique")
    return text.replace(before, after, 1)


def storage_guard(kind):
    condition = (
        "self.tile_m == 64 and self.tile_n == 32 and self.num_stages == 1 and not self.Q_in_regs"
        if kind == "forward" else
        "self.m_block_size == self.n_block_size == 32 and self.num_stages_Q == self.num_stages_dO == 1 and not self.V_in_regs"
    )
    return f'''    def _get_shared_storage_cls(self):
        # Guard the complete padded/aligned CuTE struct, not only Q/K/V/dO.
        if not ({condition}):
            raise ValueError("Private local tile configuration changed")
        storage = super()._get_shared_storage_cls()
        actual_bytes = storage.size_in_bytes()
        if actual_bytes > 101376:
            raise ValueError("Complete SM120 {kind} storage exceeds101376 bytes")
        self.tile32_complete_storage_bytes = actual_bytes
        return storage

'''


def patches():
    return {
        "flash_attn/cute/interface.py": [
            (
                "            if head_dim > 64:\n                cfg = FwdConfig(128, 64, True, True)\n",
                "            if head_dim == head_dim_v == 256:\n                cfg = FwdConfig(64, 32, True, True)\n            elif head_dim > 64:\n                cfg = FwdConfig(128, 64, True, True)\n",
            ),
            (
                "        # SM120: uses SM80 MMA with 99 KB SMEM, 128 threads (4 warps).\n        m_block_size = 64\n        n_block_size = 64\n",
                "        # Private local D256:32x32 tiles and2x2 MMA warp layouts.\n        if not (head_dim == head_dim_v == 256 and local and window_size_left == 511 and window_size_right == 0):\n            raise ValueError(\"Private SM120 packet requires original local512/D256\")\n        m_block_size = 32\n        n_block_size = 32\n",
            ),
            (
                "        AtomLayoutMSdP = 4\n        AtomLayoutNdKV = 4\n        AtomLayoutMdQ = 4\n        V_in_regs = False\n",
                "        AtomLayoutMSdP = 2\n        AtomLayoutNdKV = 2\n        AtomLayoutMdQ = 2\n        V_in_regs = False\n",
            ),
        ],
        "flash_attn/cute/flash_fwd_sm120.py": [
            ("    @staticmethod\n    def can_implement(\n", storage_guard("forward") + "    @staticmethod\n    def can_implement(\n"),
        ],
        "flash_attn/cute/flash_bwd_sm120.py": [
            ("    @staticmethod\n    def can_implement(\n", storage_guard("backward") + "    @staticmethod\n    def can_implement(\n"),
        ],
        "flash_attn/cute/flash_bwd_postprocess.py": [
            (
                "        smem_size = max(\n            cute.size_in_bytes(cutlass.Float32, self.sdQaccum_layout),\n            cute.size_in_bytes(self.dtype, self.sdQ_layout),\n        )\n",
                "        smem_size = max(\n            cute.size_in_bytes(cutlass.Float32, self.sdQaccum_layout),\n            cute.size_in_bytes(self.dtype, self.sdQ_layout),\n        )\n        if smem_size > 101376:\n            raise ValueError(\"Complete private postprocess storage exceeds101376 bytes\")\n",
            ),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}')
        return
    receipt_path = HERE / (PREFIX + "source-acquisition-v1.json")
    receipt = json.loads(receipt_path.read_text())
    for path, pin in receipt["sources"].items():
        data = (UPSTREAM / path).read_bytes()
        if sha(data) != pin["sha256"]:
            raise ValueError("Frozen upstream source changed: " + path)
    records = []
    for path, seams in patches().items():
        original = (UPSTREAM / path).read_text()
        candidate = original
        for before, after in seams:
            candidate = change(candidate, before, after)
        restored = candidate
        for before, after in reversed(seams):
            if restored.count(after) != 1:
                raise ValueError("Private inverse seam not unique")
            restored = restored.replace(after, before, 1)
        if restored != original:
            raise ValueError("Whole-source inverse differs")
        ast.parse(candidate)
        output = PATCHED / path
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and output.read_text() != candidate:
            raise ValueError("Existing private candidate differs")
        output.write_text(candidate)
        records.append({"original_path": str(UPSTREAM / path), "original_sha256": sha(original.encode()),
                        "candidate_path": str(output), "candidate_sha256": sha(candidate.encode()),
                        "seams": len(seams), "whole_source_inverse_exact": True})
    result = {"schema": "e2b_sm120_local_tile32_source_fork_v1", "status": "PRIVATE_SOURCE_FORK_COMPLETE_STORAGE_GUARDS_HELD",
              "source_acquisition": {"path": str(receipt_path), "sha256": sha(receipt_path.read_bytes())},
              "files": records, "source_files_checked": receipt["source_files"], "source_bytes_checked": receipt["source_bytes"],
              "source_patch_seams": sum(row["seams"] for row in records),
              "forward_tile": [64, 32], "backward_tile": [32, 32], "backward_MMA_warp_layout": [2, 2],
              "complete_runtime_shared_storage_guard_bytes": 101376,
              "complete_storage_guards_cover": ["forward main full CuTE struct", "backward main full CuTE struct including P/dS/statistics", "dQ/shared-KV postprocess complete shared union"],
              "preprocess_shared_storage": "No shared allocation in the pinned preprocess source for this no-learnable-sink path",
              "symbolic_forward_main_storage_bytes": 65536,
              "symbolic_backward_main_struct_bytes_with_alignment": 70656,
              "actual_CuTE_padded_layouts_or_shared_struct_evaluated": False,
              "register_spills_and_all_pipeline_kernel_resources_qualified": False,
              "mixed_precision": "BF16 inputs; FP32 logits/softmax statistics/accumulators; BF16 P and dScore before MMA; BF16 Y/leaves; grouped shared-KV accumulation in FP32 before BF16 output.",
              "dispatch_allowed": False, "numerical_qualified": False, "quality_qualified": False,
              "framework_imports": 0, "GPU_calls": 0, "compilations": 0, "tensor_reads": 0}
    output = HERE / (PREFIX + "source-proof-v1.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "seams": result["source_patch_seams"], "proof": str(output)}))


if __name__ == "__main__":
    main()
