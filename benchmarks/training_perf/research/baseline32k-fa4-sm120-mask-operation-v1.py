"""Unchanged pad32 FW/VJP diagnostic plus the private explicit-coordinate mask."""
from types import SimpleNamespace

base = __import__("baseline32k-small-sft-fa4-pad32-operation-v2")
writer = __import__("baseline32k-small-sft-fa4-local32k-worker-v1").write
TOKENS, PADDED_T, PAD = base.TOKENS, base.PADDED_T, base.PAD
LIMITS, POLICY, PARAMETERS = base.LIMITS, base.POLICY, base.PARAMETERS
native_mask, workspace_bound = base.native_mask, base.workspace_bound


def configure(binding, deadline, *, output=None, enabled=False):
    if enabled is not True or output is None:
        raise ValueError("Explicit bounded mask diagnostic and owned output required")
    original = base.configure(binding, deadline, output=output, enabled=True)

    def run(*args, **kwargs):
        try:
            result = original.run(*args, **kwargs)
        finally:
            writer(output / "mask.branch-evidence.json", binding.configuration_evidence)
        evidence = binding.configuration_evidence
        instances = evidence["actual_backward_instances"]
        if (not instances or evidence["mask_use_r2p"] is not False
                or any((row["m_block_size"], row["n_block_size"], row["AtomLayoutMSdP"],
                        row["AtomLayoutNdKV"], row["AtomLayoutMdQ"], row["num_threads"])
                       != (32, 32, 2, 2, 2, 128) for row in instances)):
            raise ValueError("Actual private BW32x32/atom2 explicit-coordinate constructor evidence required")
        result.update(schema="current32K_local_FA4_private_mask_pad32_complete_VJP_v1",
                      mask_fix_binding_evidence=evidence,
                      scope="Same pad32 diagnostic, original native/FP32 operands and gates; only private backward mask chooses explicit coordinates. No training, speed or MFU qualification.")
        return result
    return SimpleNamespace(run=run, POLICY=POLICY, LIMITS=LIMITS, native_mask=native_mask,
                           workspace_bound=workspace_bound)


if __name__ == "__main__":
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
