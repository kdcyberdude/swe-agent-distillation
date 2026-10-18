"""Retain every closed graph640 attempt and audit actual context occupancy."""
import json
from pathlib import Path
import retain_and_audit_v120 as audit

audit.RUN=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149/runs/20261018T061046Z-6ac5260e')
audit.RECORD=audit.BASE/'runs_spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149'/audit.RUN.name

if __name__=='__main__':
    receipt=audit.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-spec4-graph640-mmap-local2d-setup8-b128-w240-m120-20261018-v149/receipt.json'
    if not receipt.is_file() or not isinstance(json.loads(receipt.read_text())['exit_code'],int):
        raise ValueError('Retain only after this exact queue job is terminal')
    audit.main()
