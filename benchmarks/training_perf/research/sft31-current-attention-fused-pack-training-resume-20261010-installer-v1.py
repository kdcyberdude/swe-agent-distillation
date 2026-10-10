"""Private generic fused-pack binding; original saved contexts/strict regions."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


baseline = load(HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py",
                "private_original_centered_installer_for_fused_pack")
baseline.candidate = load(HERE / "sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py",
                          "private_generic_fused_pack_core")
require, flags, restore_flags = baseline.require, baseline.flags, baseline.restore_flags


class Owner(baseline.Owner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.incoming_fill = bool(self.torch.utils.deterministic.fill_uninitialized_memory)

    def finish(self, completed):
        record = super().finish(completed)
        record.update(packing_ledger=dict(self.core.packing_ledger),
                      fused_ledger=dict(self.core.fused_ledger), fill_ledger=dict(self.core.fill_ledger),
                      incoming_fill=self.incoming_fill,
                      final_fill=bool(self.torch.utils.deterministic.fill_uninitialized_memory))
        if completed:
            try:
                require(self.core.packing_ledger["forward_pack_calls"] == 6720
                        and self.core.packing_ledger["backward_pack_calls"] == 6720
                        and self.core.fused_ledger["launches"] == 3360,
                        "Original warm/Adam1 model visits and generic group pack counts")
                require(self.core.fill_ledger == dict(entries=360, completed=360, restored=360,
                        incoming=[self.incoming_fill] * 360, secondary_errors=[])
                        and record["final_fill"] == self.incoming_fill,
                        "Every private generic operation restores original fill policy")
            except BaseException as error:
                record["completed"] = False
                record["cleanup_errors"].append(dict(stage="generic_pack_count_contract",
                    type=type(error).__name__, message=str(error)))
                raise
        return record


baseline.Owner = Owner
build, install = baseline.build, baseline.install
