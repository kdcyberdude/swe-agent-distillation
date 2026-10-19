"""Use the retained V120 audit recipe for the closed interleaved run."""
from pathlib import Path
import retain_and_audit_v120 as audit

audit.RUN=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec_mmap_interleaved_setup8_b128_w240_m120_v125/runs/20261018T042758Z-f8d7dfdb')
audit.RECORD=audit.BASE/'runs_spec_mmap_interleaved_setup8_b128_w240_m120_v125'/audit.RUN.name

if __name__=='__main__':audit.main()
