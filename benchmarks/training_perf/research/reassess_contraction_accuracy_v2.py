"""Correct direct BF16 rounding on retained FP64 proofs; no GPU context."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contraction_accuracy_probe import assess, digest, rounded_bf16


def main():
    torch.set_num_threads(2)
    values = torch.tensor([1.00390625, 1.00390625 + 2**-40, 1.01171875,
                           -1.00390625 - 2**-40, 2**-134, 3 * 2**-134], dtype=torch.float64)
    expected = torch.tensor([1., 1.0078125, 1.015625, -1.0078125, 0., 2**-132], dtype=torch.bfloat16)
    assert torch.equal(rounded_bf16(values), expected)
    root = Path(__file__).resolve().parents[3]
    labels = ["e2b_fp64_contraction_actual_update2_gpu2_v1", "e2b_contraction_accuracy_actual_update2_gpu4_v1"]
    for label in labels:
        directory = root / "benchmarks/results/training_perf" / label
        old_path = directory / "contraction-accuracy-probe.json"
        old = json.loads(old_path.read_text())
        rows = old["coverage"]["rows"]
        correction = {"scope": old["scope"], "original_report": digest(old_path),
                      "original_worker_source": old["source"], "corrected_metric_source": digest(Path(__file__).parent.parent / "contraction_accuracy_probe.py"),
                      "reassessment_source": digest(Path(__file__)), "coverage": old["coverage"],
                      "correction": "FP64 power-of-two scaling and ties-even rounding directly to BF16 grid, avoiding FP32 double rounding; original FP64 references/operands/tolerances retained; zero-reference conditioning excluded from finite nonzero percentiles and counted separately",
                      "cpu_rounding_tests": "Six checks: midpoint-even, just-above-midpoint, odd midpoint, negative midpoint vicinity, subnormal zero tie and subnormal even tie passed",
                      "operations": {}}
        for operation, previous in old["operations"].items():
            proof_path = directory / f"{operation}-reference-proof.safetensors"
            if digest(proof_path)["sha256"] != previous["reference_proof"]["sha256"]:
                raise ValueError("Retained reference proof changed")
            proof = load_file(str(proof_path))
            reference, magnitude = proof["reference64"], proof["sum_absolute_products64"]
            rounded = rounded_bf16(reference)
            metrics = {name: assess(reference, output, magnitude, rows) for name, output in [("native", proof["native16"]), ("halo64", proof["halo16"]), ("correctly_rounded_bf16_floor", rounded)]}
            checks = []
            for check in previous["cpu_fsum_checks"]:
                h, row, d = check["index"]
                accurate = torch.tensor(check["cpu_fsum"], dtype=torch.float64)
                checks.append({**check, "bf16_rounding_agrees": bool(rounded_bf16(accurate) == rounded[h, rows.index(row), d])})
            correction["operations"][operation] = {"metrics": metrics, "cpu_fsum_checks": checks,
                "proof": digest(proof_path), "consistency_diagnostics": previous["consistency_diagnostics"],
                "exact_floor_differs_from_torch_direct_cast_count": int((rounded.view(torch.int16) != reference.to(torch.bfloat16).view(torch.int16)).sum()),
                "budget_decision_changed": {name: metrics[name]["passes_prespecified_component_budget"] != previous["metrics"][name]["passes_prespecified_component_budget"] for name in metrics}}
            print(label, operation, {name: {"passes": m["passes_prespecified_component_budget"], "element_violations": len(m["elementwise_violations"]), "row_violations": len(m["row_violation_coordinates"])} for name, m in metrics.items()}, flush=True)
        output = directory / "contraction-accuracy-correct-rounding-v2.json"
        with output.open("x") as stream:
            json.dump(correction, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(digest(output), flush=True)


if __name__ == "__main__":
    main()
