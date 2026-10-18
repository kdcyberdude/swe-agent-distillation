"""Reuse the retained occupancy/attempt audit for the closed one-draft screen."""
from pathlib import Path
import retain_and_audit_v120 as audit

audit.RUN=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec1_mmap_local2d_setup8_b128_w240_m120_v132/runs/20261018T045853Z-55c99ae9')
audit.RECORD=audit.BASE/'runs_spec1_mmap_local2d_setup8_b128_w240_m120_v132'/audit.RUN.name

if __name__=='__main__':audit.main()
