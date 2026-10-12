"""Prepare the source-pinned mask hypothesis; only root can issue fresh authority."""
import argparse
import ast
import copy
from pathlib import Path

worker = __import__("baseline32k-fa4-sm120-mask-worker-v1")
controller = __import__("baseline32k-fa4-sm120-mask-controller-v1")
HERE = worker.HERE
PROOF = HERE / (worker.PREFIX + "CPUproof-v1.json")
INCOMING = HERE / "baseline32k-small-sft-fa4-pad32-incoming-tail-readout-v1.json"


def sources():
    pending = [worker.ENTRY, Path(controller.__file__).resolve(), Path(__file__).resolve(),
               HERE / (worker.PREFIX + "CPUproof-v1.py")]
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args:
                name = node.args[0]
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    target = HERE / (name.value + ".py")
                    if target.is_file():
                        pending.append(target.resolve())
    seen.update(worker.config.DESTINATIONS.values())
    return {str(path): worker.sha(path) for path in seen}


def build():
    value = copy.deepcopy(worker.read(worker.base.PREP))
    value.update(schema="current32K_local_FA4_private_mask_pad32_PREP_v1",
                 job_label="baseline32k-small-SFT-FA4-private-mask-pad32-SM120-v1",
                 mask_fix=worker.MASK_CONTRACT, mask_candidate_source_proof={"path": str(PROOF), "sha256": worker.sha(PROOF) if PROOF.exists() else None},
                 actual_backward_branch_evidence="Owned mask.branch-evidence.json is written even on operation failure; actual private constructor must be observed",
                 retained_incoming_tail_witness={"path": str(INCOMING), "sha256": worker.sha(INCOMING)},
                 decision="Does fixing the proven stride8/stride16 mask mismatch remove the gross retained FW/VJP error and seven future KV leak rows? All original tolerances and qualification holds remain.",
                 actual_compile_or_numerical_qualified=False)
    value["source_sha256"].update(sources())
    value["source_sha256"][str(INCOMING)] = worker.sha(INCOMING)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        worker.write(worker.PREP, build())
    else:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
