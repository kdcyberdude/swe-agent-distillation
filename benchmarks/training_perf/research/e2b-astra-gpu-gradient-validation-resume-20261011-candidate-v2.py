"""Source-only exact gradient scheduling candidate; no automatic GPU dispatch."""
import ast
import hashlib

ORIGINAL_SHA256 = 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
BEFORE = '''        gradients = hashlib.sha256()
        norm_squared = torch.zeros((), dtype=torch.float64, device=device)
        saved_gradients = {}
        nonzero_a_gradients = 0
        for index, p in enumerate(parameters):
            if p.grad is None:
                raise RuntimeError("Missing adapter gradient")
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            if not torch.isfinite(g).all():
                raise RuntimeError("Nonfinite adapter gradient")
            if args.trajectory and "lora_A" in parameter_names[index] and bool(g.ne(0).any()):
                nonzero_a_gradients += 1
            gradients.update(g.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            if repetition == 1:
                saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()
            norm_squared += g.double().square().sum()
'''
AFTER = '''        gradients = hashlib.sha256()
        norm_squared = torch.zeros((), dtype=torch.float64, device=device)
        saved_gradients = {}
        nonzero_a_gradients = 0
        finite_flags = []
        nonzero_a_flags = []
        gradient_byte_parts = []
        for index, p in enumerate(parameters):
            if p.grad is None:
                raise RuntimeError("Missing adapter gradient")
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            finite_flags.append(torch.isfinite(g).all())
            if args.trajectory and "lora_A" in parameter_names[index]:
                nonzero_a_flags.append(g.ne(0).any())
            gradient_byte_parts.append(g.detach().contiguous().view(torch.uint8).reshape(-1))
            if repetition == 1:
                saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()
            norm_squared += g.double().square().sum()
        validation_flags = torch.stack(finite_flags + nonzero_a_flags).cpu().tolist()
        if not all(validation_flags[:len(finite_flags)]):
            raise RuntimeError("Nonfinite adapter gradient")
        nonzero_a_gradients = sum(validation_flags[len(finite_flags):])
        gradients.update(torch.cat(gradient_byte_parts).cpu().numpy().tobytes())
        del finite_flags, nonzero_a_flags, gradient_byte_parts, validation_flags
'''


def fork_source(source):
    assert hashlib.sha256(source.encode()).hexdigest() == ORIGINAL_SHA256
    assert source.count(BEFORE) == 1 and AFTER not in source
    changed = source.replace(BEFORE, AFTER)
    ast.parse(changed)
    assert inverse_source(changed) == source
    return changed


def inverse_source(changed):
    assert changed.count(AFTER) == 1
    return changed.replace(AFTER, BEFORE)


if __name__ == '__main__':
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","framework_imports":0,"GPU_calls":0}')
