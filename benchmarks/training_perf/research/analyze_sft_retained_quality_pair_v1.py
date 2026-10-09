"""Matched quality readout with explicit audited teardown-timeout evidence."""
import argparse
import json
from pathlib import Path

import analyze_sft_quality_pair_v2 as reader
import completed_sft_output_v1 as terminal

PINS = {reader: "96bcc43ae7e56a5e9dceb0bac98820e34f0c9e8206e5f7dfee20cd26367f4344",
    terminal: "1833a8be59b02edeac5fe452702685e7bea69dee6a079b3c55da45bf0fd6e971"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--native-retained-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for module, expected in PINS.items():
        if reader.sha(Path(module.__file__)) != expected:
            raise ValueError("Pinned statistical/admission helper changed")
    proof = args.native_retained_proof.resolve()
    result = reader.analyze(args.native.resolve(), args.candidate.resolve(),
        completion_check=lambda item: item["path"] == args.native.resolve() and terminal.admissible(item, proof))
    result.update(kind="sft_quality_pair_analysis_v3", analysis_source_sha256=reader.sha(Path(__file__)),
        shared_quality_reader_sha256=PINS[reader],
        terminal_output_admission={"path": str(proof), "sha256": reader.sha(proof), "helper_sha256": PINS[terminal]},
        lifecycle_scope="Raw parent timeout retained; only audited complete training/scoring/export measurements admitted. No successful-parent or complete-pipeline-energy claim.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2); stream.write("\n")
    print(json.dumps({"output": str(args.output), "status": result["status"], "sha256": reader.sha(args.output)}))


if __name__ == "__main__":
    main()
