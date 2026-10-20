"""Re-arm the authorized restorer lost on reboot, for the unqueued recovery."""
try:
    from . import large_sft50_restore_backend10_v1 as parent
except ImportError:
    import large_sft50_restore_backend10_v1 as parent


if __name__=='__main__':
    parent.LABEL='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v3'
    parent.RECEIPT=parent.A.parent/'gpu_queue/jobs'/parent.LABEL/'receipt.json'
    parent.DECISION=parent.A/'cache33_backend10_user_approval_v2.json'
    parent.LOG=parent.A/'cache33_backend10_restoration_v2.jsonl'
    parent.READY=parent.A/'cache33_backend10_restoration_ready_v2.json'
    parent.__file__=__file__
    parent.main()
