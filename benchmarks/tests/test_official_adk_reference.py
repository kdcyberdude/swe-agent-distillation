"""The reference preparation must preserve the organizer's evaluation code."""

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


REFERENCE = Path(__file__).resolve().parents[1] / "official_adk"
spec = importlib.util.spec_from_file_location("official_adk_prepare", REFERENCE / "prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_preserves_evaluation_and_only_adds_model_selection_and_guards(tmp_path):
    output = tmp_path / "reference"
    prepare.prepare("exampleuser", output)
    upstream = json.loads((REFERENCE / "organizer.ipynb").read_text())
    generated = json.loads((output / "gemma31b.ipynb").read_text())
    assert len(generated["cells"]) == len(upstream["cells"])
    for index, (before, after) in enumerate(zip(upstream["cells"], generated["cells"])):
        original = prepare.source(before)
        actual = prepare.source(after)
        if index == 4:
            assert actual == original.replace(
                "MODEL_NAME = 'gemma-4-12b-it-qat-w4a16-ct'",
                "MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'",
            )
        elif index in (2, 8):
            assert actual.endswith(original)
            assert len(actual) > len(original)
        else:
            assert actual == original
        if after["cell_type"] == "code":
            compile(actual, f"cell-{index}", "exec")
            assert after["outputs"] == []


def test_targets_private_user_notebook_and_preserves_runtime_inputs(tmp_path):
    output = tmp_path / "reference"
    prepare.prepare("exampleuser", output)
    metadata = json.loads((output / "kernel-metadata.json").read_text())
    upstream = json.loads((REFERENCE / "organizer-kernel-metadata.json").read_text())
    assert metadata["id"] == "exampleuser/gemma31b-official-adk-reproduction"
    assert "id_no" not in metadata
    assert metadata["is_private"] is True
    assert metadata["docker_image_pinning_type"] == "original"
    for key in ("docker_image", "machine_shape", "enable_internet", "model_sources",
                "dataset_sources", "competition_sources"):
        assert metadata[key] == upstream[key]


def test_modified_upstream_source_is_rejected_before_output(tmp_path, monkeypatch):
    for name in ("source-lock.json", "organizer.ipynb", "organizer-kernel-metadata.json"):
        (tmp_path / name).write_bytes((REFERENCE / name).read_bytes())
    with (tmp_path / "organizer.ipynb").open("a") as stream:
        stream.write(" ")
    monkeypatch.setattr(prepare, "HERE", tmp_path)
    with pytest.raises(ValueError, match="Pinned organizer source changed"):
        prepare.prepare("exampleuser", tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_existing_output_is_preserved(tmp_path):
    retained = tmp_path / "existing.json"
    retained.write_bytes(b"prior run evidence")
    with pytest.raises(FileExistsError):
        prepare.prepare("exampleuser", tmp_path)
    assert retained.read_bytes() == b"prior run evidence"


@pytest.mark.parametrize("owner", ["", "user/other", "https://kaggle.com/user"])
def test_rejects_ambiguous_owner(tmp_path, owner):
    with pytest.raises(ValueError, match="Kaggle username"):
        prepare.prepare(owner, tmp_path / "output")


@pytest.fixture
def local_data(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "data/tasks.jsonl").write_text(
        '\n'.join(json.dumps({"instance_id": name}) for name in ("task_b", "task_a", "task_c"))
    )
    (tmp_path / "benchmarks/task_ids.json").write_text(json.dumps(["task_a", "task_b", "task_c"]))
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    return tmp_path


def test_local_task_selection_keeps_dataset_order_and_canonical_numbers(local_data):
    selected = prepare.task_selection(2)
    assert selected["available"] == 3
    assert selected["selected"] == [
        {"number": 2, "instance_id": "task_b"}, {"number": 1, "instance_id": "task_a"},
    ]
    assert len(prepare.task_selection(3)["selected"]) == 3
    assert len(prepare.task_selection()["selected"]) == 3


@pytest.mark.parametrize("limit", [0, -1, 4])
def test_local_rejects_invalid_task_counts(local_data, limit):
    with pytest.raises(ValueError, match="limit must be positive|local dataset has"):
        prepare.task_selection(limit)


def test_local_prepares_all_tasks_with_runtime_overrides_and_no_execution(local_data):
    output = local_data / "run"
    prepare.prepare(None, output, local=True, options={'minutes': 15, 'context_length': 65536,
                                                                 'competition_settings': False})
    for name in ('runtime.py', 'benchmark.py', 'local_settings.py', 'agent_profiles.py'):
        assert (output / name).read_bytes() == (REFERENCE / name).read_bytes()
        compile((output / name).read_text(), name, 'exec')
    launcher = (output / "run-local.sh").read_text()
    assert '"$@"' in launcher
    assert 'benchmark.py' in launcher
    subprocess.run(["bash", "-n", str(output / "run-local.sh")], check=True)
    assert not (output / "kernel-metadata.json").exists()
    selected = json.loads((output / "selected-tasks.json").read_text())
    assert selected["available"] == len(selected['selected']) == 3
    config = json.loads((output / 'run-config.json').read_text())
    assert config['minutes'] == 15
    assert config['context_length'] == 65536
    assert config['compaction_tokens'] is None  # Resolve context settings at execution time.


def test_mini_profile_packages_only_submission_inputs(local_data):
    import zipfile

    output = local_data / 'mini-run'
    prepare.prepare(None, output, local=True, options={
        'agent_profile': 'mini-swe', 'competition_settings': True, 'max_output_tokens': 8192})
    source = output / 'mini-swe-submission'
    assert 'max_output_tokens' in (source / 'agent.yaml').read_text()
    with zipfile.ZipFile(output / 'submission.zip') as archive:
        assert set(archive.namelist()) == {'agent.yaml', 'eval_config.yaml', 'prompts/system.md'}
        for name in archive.namelist():
            assert archive.read(name) == (source / name).read_bytes()
        assert 'compaction_tokens' not in archive.read('agent.yaml').decode()
    budgets = json.loads((source / 'eval_config.yaml').read_text())['evaluation']
    assert budgets['max_tool_calls'] == 200
    assert budgets['max_time_minutes'] == 60
    assert budgets['max_turns'] == 800


def test_default_prepare_packages_pi_profile(local_data):
    import zipfile

    output = local_data / 'pi-run'
    prepare.prepare(None, output, local=True, options={})
    source = output / 'pi-submission'
    agent = (source / 'agent.yaml').read_text()
    assert 'name: pi\n' in agent
    assert 'tools: [read_file, run_command, edit_file, write_file, submit_patch]' in agent
    assert (source / 'prompts/system.md').read_bytes() == (REFERENCE / 'profiles/pi/system.md').read_bytes()
    with zipfile.ZipFile(output / 'submission.zip') as archive:
        assert set(archive.namelist()) == {'agent.yaml', 'eval_config.yaml', 'prompts/system.md'}
        assert archive.read('agent.yaml') == (source / 'agent.yaml').read_bytes()
