"""CPU-only sampled numerical interpretation and conditional cancellation bound."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contraction_accuracy_probe import digest, rounded_bf16


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[3]
    base = root / "benchmarks/results/training_perf"
    labels = ["e2b_fp64_contraction_actual_update2_gpu2_v1", "e2b_contraction_accuracy_actual_update2_gpu4_v1"]
    report = {"scope": "Two actual native-update2 first-local captures;57prespecified rows each, all8heads/256dims; no all-row, full-attention, long-training quality or tolerance-change claim",
              "accuracy_decision": "AV native/halo pass sampled declared budgets on bothcases; dQ both pass GPU4 but both violate one same GPU2 coordinate; original strict failure preserved",
              "repeatability_decision": "Reconstructed native/halo products reproduce their retained actual output/query arrays; retained K/V unchanged; byte differences between native/halo remain diagnostics",
              "training_quality": "UNMEASURED; different resulting weights are not a quality verdict",
              "source": digest(Path(__file__)), "cases": [],
              "primary_sources": [
                  {"url": "https://docs.nvidia.com/cuda/floating-point/index.html#dot-product-an-accuracy-example", "supports": "Floating-point dot products depend on accumulation order; ordinary FMA and tree implementations can have different errors"},
                  {"url": "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma", "supports": "BF16 MMA accumulation is at least single precision; accumulation order/rounding/subnormal handling unspecified"}]}
    for label in labels:
        directory = base / label
        corrected_path = directory / "contraction-accuracy-correct-rounding-v2.json"
        corrected = json.loads(corrected_path.read_text())
        original_path = directory / "contraction-accuracy-probe.json"
        original = json.loads(original_path.read_text())
        rows = corrected["coverage"]["rows"]
        case = {"tokens": original["tokens"], "physical_gpu": original["execution_gpu"],
                "coverage": corrected["coverage"], "report": digest(corrected_path), "original_report": digest(original_path),
                "plan": original["plan"], "source_receipt": digest(directory / "correction-source-evidence.json"), "operations": {}}
        for operation in ["AV", "dQ"]:
            proof_path = directory / f"{operation}-reference-proof.safetensors"
            proof = load_file(str(proof_path))
            reference = proof["reference64"]
            native, halo = proof["native16"].double(), proof["halo16"].double()
            nerr, herr = (native-reference).abs(), (halo-reference).abs()
            changed = native != halo
            rms = float(reference.square().mean().sqrt())
            metrics = corrected["operations"][operation]["metrics"]
            case["operations"][operation] = {
                "assessed_elements": reference.numel(), "proof": digest(proof_path),
                "native_violations": len(metrics["native"]["elementwise_violations"]),
                "halo_violations": len(metrics["halo64"]["elementwise_violations"]),
                "native_row_violations": len(metrics["native"]["row_violation_coordinates"]),
                "halo_row_violations": len(metrics["halo64"]["row_violation_coordinates"]),
                "native_relative_rmse": metrics["native"]["relative_rmse"],
                "halo_relative_rmse": metrics["halo64"]["relative_rmse"],
                "correct_rounding_floor_relative_rmse": metrics["correctly_rounded_bf16_floor"]["relative_rmse"],
                "changed_entries": int(changed.sum()), "candidate_closer_changed_entries": int(((herr<nerr)&changed).sum()),
                "candidate_farther_changed_entries": int(((herr>nerr)&changed).sum()),
                "candidate_equal_error_changed_entries": int(((herr==nerr)&changed).sum()),
                "native_halo_difference_rms_divided_by_reference_rms": float((halo-native).square().mean().sqrt()/rms),
                "cpu_fsum_checks": len(corrected["operations"][operation]["cpu_fsum_checks"]),
                "fsum_exact_fp64": all(c["absolute_difference"]==0 for c in corrected["operations"][operation]["cpu_fsum_checks"])}
            if label == labels[0] and operation == "dQ":
                h, row, feature = 3, 500, 201
                r = rows.index(row)
                products = proof["matrix16_selected"][h,r].double()*proof["operand16"][h,:,feature].double()
                values = products[products!=0].numpy()
                n, u = len(values), 2**-24
                gamma = n*u/(1-n*u)
                absolute_sum = float(abs(values).sum())
                value = float(reference[h,r,feature])

                def serial(array):
                    total = np.float32(0.)
                    for number in array:
                        total = np.float32(total+number)
                    return float(total)

                single = values.astype(np.float32)
                tree = single.copy()
                while len(tree)>1:
                    tree = np.concatenate((tree[:len(tree)//2*2:2]+tree[1:len(tree)//2*2:2], tree[-1:] if len(tree)%2 else np.array([],dtype=np.float32)))
                orders = {"forward": serial(single), "reverse": serial(single[::-1]), "pairwise": float(tree[0]),
                          "magnitude_ascending": serial(single[np.argsort(abs(single))])}
                spacing = 2**(math.floor(math.log2(abs(float(rounded_bf16(torch.tensor(value,dtype=torch.float64))))))-7)
                bound = gamma*absolute_sum + .5*spacing
                report["gpu2_dq_strict_failure"] = {"index": [h,row,feature], "reference": value,
                    "nonzero_products": n, "products_exactly_representable_in_fp32": bool(np.equal(single.astype(np.float64),values).all()),
                    "absolute_product_sum": absolute_sum, "cancellation_condition": absolute_sum/abs(value),
                    "fp32_unit_roundoff_assumption": u, "gamma_n": gamma,
                    "conditional_fp32_sum_bound_plus_half_bf16_ulp": bound,
                    "predeclared_elementwise_budget": 1.5*spacing+1e-6*rms,
                    "native": {"value": float(native[h,r,feature]), "absolute_error": float(nerr[h,r,feature]), "fraction_of_conditional_bound": float(nerr[h,r,feature])/bound},
                    "halo": {"value": float(halo[h,r,feature]), "absolute_error": float(herr[h,r,feature]), "fraction_of_conditional_bound": float(herr[h,r,feature])/bound},
                    "incremental_candidate_absolute_error": float(herr[h,r,feature]-nerr[h,r,feature]),
                    "ordinary_fp32_orders": {name: {"fp32_value": result, "fp32_absolute_error": abs(result-value),
                        "bf16_output": float(rounded_bf16(torch.tensor(result,dtype=torch.float64)))} for name,result in orders.items()},
                    "interpretation": "Cancellation explains why output-relative ULP alone can be stricter than ordinary FP32 summation accuracy. Conditional gamma_n derives from n RNE FP32 addition/FMA roundings with normal exact represented products; PTX does not guarantee that detailed scalar model for tensor-core MMA. This is a conservative explanatory diagnostic, not a new pass gate or training guarantee. Native and halo strict failures remain. Candidate adds one BF16 step at this outlier, but total sampled error remains nearly at BF16 quantization floor; quality significance remains unmeasured."}
        report["cases"].append(case)
    report["prospective_decision"] = "A future prospective condition-aware absolute accumulation envelope is mathematically justified, accompanied by row errors and important-gradient/outlier coverage, but gamma_n is too loose to be the sole quality gate. Do not retroactively reclassify existing strict failures. AV-only is the better next training-quality candidate; dQ's roughly1% marginal training gain warrants a precision/performance tradeoff before integration."
    output = Path(__file__).with_name("fp64-contraction-sampled-interpretation-v1.json")
    with output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(digest(output))


if __name__ == "__main__":
    main()
