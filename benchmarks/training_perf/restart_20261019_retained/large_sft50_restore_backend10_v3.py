"""Take over restoration for the corrected, still unstarted one600 trial."""
try:
    from . import large_sft50_restore_backend10_v1 as parent
except ImportError:
    import large_sft50_restore_backend10_v1 as parent


if __name__=='__main__':
    parent.LABEL='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'
    parent.RECEIPT=parent.A.parent/'gpu_queue/jobs'/parent.LABEL/'receipt.json'
    parent.DECISION=parent.A/'cache33_backend10_user_approval_v3.json'
    parent.LOG=parent.A/'cache33_backend10_restoration_v3.jsonl'
    parent.READY=parent.A/'cache33_backend10_restoration_ready_v3.json'
    parent.__file__=__file__
    parent.main()
