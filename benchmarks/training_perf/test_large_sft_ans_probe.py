import pytest

from types import SimpleNamespace

from benchmarks.training_perf.large_sft_ans_probe import codec_identity, logical_bytes, validate


def test_screen_rejects_unbounded_resources_and_changed_inputs():
    plan = dict(physical_gpus=[3, 0], GPU_UUIDs=['uuid']*6,
        worker_seconds=180, host_bound_GiB=12, GPU_bound_GiB=6,
        repetitions=5, updates=0, nvcomp_version='6.0.0.12',
        cases=[dict(rows=n, gate_up={}, down={}) for n in (1024, 1024, 468)])
    assert validate(plan) is plan
    for change in (dict(physical_gpus=[3, 6]), dict(worker_seconds=181),
                   dict(host_bound_GiB=13), dict(GPU_bound_GiB=7), dict(updates=1),
                   dict(repetitions=500), dict(nvcomp_version='latest'),
                   dict(cases=[dict(rows=1024, gate_up={}, down={})]*3)):
        with pytest.raises(AssertionError):
            validate({**plan, **change})


def test_codec_identity_uses_pinned_distribution_build_and_local_module(tmp_path):
    directory = tmp_path/'codec'
    directory.mkdir()
    metadata = directory/'nvidia_nvcomp_cu13-6.0.0.12.dist-info'
    metadata.mkdir()
    (metadata/'METADATA').write_text('Name: nvidia-nvcomp-cu13\nVersion: 6.0.0.12\n')
    module = SimpleNamespace(__file__=str(directory/'module.py'), __version__='6.0.0')
    plan = dict(codec_directory=str(directory), nvcomp_version='6.0.0.12')
    assert codec_identity(module, plan) == dict(nvcomp_version='6.0.0.12', nvcomp_binary_version='6.0.0')
    with pytest.raises(AssertionError):
        codec_identity(module, {**plan, 'nvcomp_version':'6.0.0.13'})
    with pytest.raises(AssertionError):
        codec_identity(SimpleNamespace(__file__=str(tmp_path/'foreign.py')), plan)


def test_logical_byte_view_trims_exported_slack_and_rejects_wrong_pointer_or_short_view():
    import torch

    class Buffer:
        def __init__(self, length=8, pointer_offset=0):
            self.tensor = torch.arange(32, dtype=torch.uint8)
            self.size = self.buffer_size = length
            self.item_size = 1
            self.__cuda_array_interface__ = dict(data=(self.tensor.data_ptr()+pointer_offset, False))

        def __dlpack__(self, stream=None):
            return self.tensor.__dlpack__()

        def __dlpack_device__(self):
            return self.tensor.__dlpack_device__()

    buffer = Buffer()
    result, exported = logical_bytes(torch, buffer)
    assert exported == 32 and result.tolist() == list(range(8))
    assert result.data_ptr() == buffer.tensor.data_ptr()
    for bad in (Buffer(length=33), Buffer(pointer_offset=1)):
        with pytest.raises(AssertionError):
            logical_bytes(torch, bad)
