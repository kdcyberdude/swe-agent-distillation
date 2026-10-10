"""Default-off empty-buffer initialization ablation for the owned manual core."""
from types import SimpleNamespace


def create(torch, core, *, enabled=False):
    if not enabled:
        raise RuntimeError("Empty-fill ablation requires explicit admission")
    ledger = dict(entries=0, completed=0, restored=0, incoming=[], secondary_errors=[])

    def wrap(function):
        def call(*args, **kwargs):
            if core.flags() != [True, False, False, False, False]:
                raise ValueError("Existing strict manual region must enclose the ablation")
            setting = torch.utils.deterministic
            incoming = bool(setting.fill_uninitialized_memory)
            primary = None
            ledger["entries"] += 1
            ledger["incoming"].append(incoming)
            try:
                setting.fill_uninitialized_memory = False
                if setting.fill_uninitialized_memory:
                    raise RuntimeError("Actual scoped empty-fill disable failed")
                result = function(*args, **kwargs)
                if setting.fill_uninitialized_memory or core.flags() != [True, False, False, False, False]:
                    raise RuntimeError("Owned core changed the scoped policy")
                ledger["completed"] += 1
                return result
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    setting.fill_uninitialized_memory = incoming
                    if bool(setting.fill_uninitialized_memory) != incoming:
                        raise RuntimeError("Incoming empty-fill setting was not restored")
                    ledger["restored"] += 1
                except BaseException as error:
                    ledger["secondary_errors"].append(dict(type=type(error).__name__, message=str(error)))
                    if primary is None:
                        raise

        return call

    return SimpleNamespace(**{**vars(core), "forward": wrap(core.forward),
        "vjp": wrap(core.vjp), "fill_ledger": ledger})
