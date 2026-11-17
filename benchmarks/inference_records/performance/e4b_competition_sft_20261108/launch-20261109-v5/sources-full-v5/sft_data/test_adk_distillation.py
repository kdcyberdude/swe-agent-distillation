"""Pure protocol conversion checks using synthetic external episodes only."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adk_distillation import convert_episode, cleanup_command


SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def action(command, call_id="call-1", **extra):
    return {"role": "assistant", "content": "Inspect the file.",
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": "bash", "arguments": {"command": command}}}],
            **extra}


def episode():
    return {"source": {"dataset_id": "nvidia/Open-SWE-Traces", "revision": "a" * 40,
                       "record_id": "external-synthetic-1", "resolved": True,
                       "task_text": "Fix café rendering.\nKeep the public API.",
                       "metadata": {"teacher_instructions": "DO NOT COPY METADATA"}},
            "axes": {"family": "rendering_widgets", "tags": ["unicode"]},
            "messages": [{"role": "system", "content": "TEACHER SYSTEM INSTRUCTIONS"},
                         {"role": "user", "content": "TEACHER USER INSTRUCTIONS"},
                         action("printf 'café\\n'\ncat /testbed/file.py /testbed_old /testbed-like /other/testbed"),
                         {"role": "tool", "content": '{"returncode":0,"output":"/testbed/file.py café\\n/testbed_old"}'},
                         action(f"echo {SENTINEL} && cat patch.txt", "finish")]}


class ConversionTest(unittest.TestCase):
    def test_full_conversion_preserves_text_provenance_and_source(self):
        original = episode()
        original["messages"][2]["reasoning_content"] = "Published reasoning before inspecting /testbed/file.py."
        original["messages"][2]["provider_metadata"] = {"note": "HIDDEN PROVIDER DATA"}
        original["messages"][3].update(tool_call_id="call-1", tool_call_ids=["call-1"], name="bash")
        before = deepcopy(original)
        converted = convert_episode(original, "ADK SYSTEM")
        self.assertEqual(original, before)
        self.assertEqual(converted["axes"], before["axes"])
        self.assertIsNot(converted["axes"], original["axes"])
        self.assertIsNot(converted["source"]["metadata"], original["source"]["metadata"])
        messages = converted["messages"]
        self.assertEqual(messages[:2], [
            {"role": "system", "content": "ADK SYSTEM"},
            {"role": "user", "content": original["source"]["task_text"] +
             "\n\nRepository workspace: /workspace."}])
        call = messages[2]["tool_calls"][0]
        self.assertEqual(call, {"id": "call-1", "type": "function", "function": {
            "name": "run_command", "arguments": {"command":
                "cd /workspace && printf 'café\\n'\ncat /workspace/file.py /testbed_old /testbed-like /other/testbed"}}})
        self.assertEqual(messages[3], {"role": "tool", "content":
            '{"returncode":0,"output":"/workspace/file.py café\\n/testbed_old"}',
            "tool_call_id": "call-1", "name": "run_command"})
        self.assertEqual(messages[-1]["tool_calls"], [{"id": "finish", "type": "function",
            "function": {"name": "submit_patch", "arguments": {}}}])
        prompt = json.dumps(messages, ensure_ascii=False)
        self.assertEqual(messages[2]['content'], '')
        self.assertEqual(messages[2]['reasoning_content'],
                         'Published reasoning before inspecting /workspace/file.py.\n\nInspect the file.')
        self.assertEqual(messages[-1]['reasoning_content'], 'Inspect the file.')
        self.assertEqual([s['field'] for s in messages[2]['reasoning_provenance']],
                         ['reasoning_content', 'content'])
        for private in ("TEACHER", "HIDDEN PROVIDER DATA", "DO NOT COPY METADATA"):
            self.assertNotIn(private, prompt)
        expected_hash = hashlib.sha256(json.dumps(before["messages"], sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(converted["source"]["original_messages_sha256"], expected_hash)
        self.assertEqual(converted["source"]["protocol_conversion_version"], "mini-bash-to-adk-v5")
        self.assertIs(converted["source"]["original_source_resolved"], True)
        self.assertEqual(converted["source"]["verification"], "publisher_resolved_not_locally_replayed")
        self.assertEqual({call["function"]["name"] for message in messages
                          for call in message.get("tool_calls", [])}, {"run_command", "submit_patch"})

    def test_source_harness_is_not_reintroduced_as_the_native_task(self):
        candidate = episode()
        candidate['source']['task_text'] = ('Source prefix\n--- BEGIN ISSUE ---\nFix /testbed/a.py.\n'
                                             '--- END ISSUE ---\nUse fenced bash and cat patch.txt.')
        converted = convert_episode(candidate, 'Native ADK instructions')
        self.assertEqual(converted['messages'][1]['content'],
                         'Fix /workspace/a.py.\n\nRepository workspace: /workspace.')
        self.assertEqual(candidate['source']['task_text'], converted['source']['task_text'])

    def test_nonroot_source_workspace_is_mapped_without_rewriting_other_paths(self):
        candidate = episode()
        candidate['messages'][2]['tool_calls'][0]['function']['arguments']['command'] = (
            'ls /home/nonroot/testbed/a.py /other/home/nonroot/testbed/a.py')
        converted = convert_episode(candidate,'ADK')
        self.assertEqual(converted['messages'][2]['tool_calls'][0]['function']['arguments']['command'],
            'cd /workspace && ls /workspace/a.py /other/home/nonroot/testbed/a.py')

    def test_legacy_patch_cleanup_preserves_output_status_and_productive_edits(self):
        for tracked in (False,True):
            for status in (0,7):
                with self.subTest(tracked=tracked,status=status), tempfile.TemporaryDirectory(prefix='cleanup fixture ') as directory:
                    root = Path(directory)
                    def git(*args):
                        return subprocess.run(['git',*args],cwd=root,capture_output=True,text=True,check=True)
                    git('init','-q')
                    (root/'code.py').write_text('before\n')
                    if tracked:
                        (root/'patch.txt').write_text('baseline artifact\n')
                    git('add','.')
                    git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid',
                        '-c','commit.gpgsign=false','-c','core.hooksPath=/dev/null','commit','-qm','fixture')
                    (root/'code.py').write_text('after\n')
                    (root/'patch.txt').write_text('teacher artifact\n')
                    git('add','patch.txt')
                    result = subprocess.run(['bash','-c',cleanup_command(f"printf 'visible\\n'; exit {status}",root)],
                                            cwd=root,capture_output=True,text=True)
                    self.assertEqual((result.returncode,result.stdout,result.stderr),(status,'visible\n',''))
                    self.assertEqual((root/'code.py').read_text(),'after\n')
                    self.assertEqual((root/'patch.txt').exists(),tracked)
                    if tracked:
                        self.assertEqual((root/'patch.txt').read_text(),'baseline artifact\n')
                    self.assertEqual(git('diff','HEAD','--','patch.txt').stdout,'')

    def test_supported_terminal_forms_and_historical_terminal_observation(self):
        for command in (f"echo {SENTINEL}", f"echo '{SENTINEL}'",
                        f'echo "{SENTINEL}" && cat /testbed/patch.txt',
                        f"echo {SENTINEL} && cat 'patch.txt'"):
            with self.subTest(command=command):
                candidate = episode()
                candidate["messages"][-1] = action(command, "finish")
                candidate["messages"].extend([
                    {"role": "tool", "tool_call_ids": ["finish"], "content":
                     json.dumps({"returncode": 0, "output": SENTINEL + "\nexternal patch text"})},
                    {"role": "assistant", "content": "The change is complete."}])
                converted = convert_episode(candidate, "ADK")
                self.assertEqual(len(converted["messages"]), 5)
                self.assertEqual(converted["messages"][-1]["tool_calls"][0]["function"],
                                 {"name": "submit_patch", "arguments": {}})

    def test_missing_ids_are_stable_and_observations_match(self):
        candidate = episode()
        for message in candidate["messages"]:
            for call in message.get("tool_calls", []):
                call["id"] = None
        first = convert_episode(candidate, "ADK")
        self.assertEqual(first, convert_episode(candidate, "ADK"))
        first_id = first["messages"][2]["tool_calls"][0]["id"]
        self.assertTrue(first_id)
        self.assertEqual(first["messages"][3]["tool_call_id"], first_id)

    def test_generated_ids_do_not_collide_with_preserved_source_ids(self):
        candidate = episode()
        candidate["messages"][2]["tool_calls"][0]["id"] = None
        candidate["messages"][-1]["tool_calls"][0]["id"] = "adk_distillation_call_1"
        converted = convert_episode(candidate, "ADK")
        first = converted["messages"][2]["tool_calls"][0]["id"]
        final = converted["messages"][-1]["tool_calls"][0]["id"]
        self.assertNotEqual(first, final)
        self.assertEqual(final, "adk_distillation_call_1")

    def test_path_replacement_respects_absolute_workspace_boundaries(self):
        candidate = episode()
        candidate["messages"][2]["tool_calls"][0]["function"]["arguments"]["command"] = (
            "cd '/testbed' && echo /testbed/sub /testbed2 /testbed.ext x/testbed /testbed-like")
        converted = convert_episode(candidate, "ADK")
        command = converted["messages"][2]["tool_calls"][0]["function"]["arguments"]["command"]
        self.assertEqual(command, "cd /workspace && cd '/workspace' && echo /workspace/sub "
                         "/testbed2 /testbed.ext x/testbed /testbed-like")

    def test_initial_instructions_and_unselected_episode_fields_do_not_enter_prompt(self):
        candidate = episode()
        candidate["final_patch"] = "DO NOT COPY FINAL PATCH"
        candidate["source"]["metadata"]["reference_patch"] = "DO NOT COPY SOURCE PATCH"
        converted = convert_episode(candidate, "ADK")
        self.assertNotIn("final_patch", converted)
        self.assertNotIn("DO NOT COPY", json.dumps(converted["messages"]))

    def test_privileged_message_metadata_is_rejected_at_any_depth(self):
        for metadata in ({"reference_patch": "secret"}, {"nested": [{"verifier": "secret"}]},
                         {"privileged": {"answer": "secret"}}, {"gold_patch": "secret"}):
            with self.subTest(metadata=metadata):
                candidate = episode()
                candidate["messages"][2]["metadata"] = metadata
                with self.assertRaises(ValueError):
                    convert_episode(candidate, "ADK")
        candidate = episode()
        candidate["messages"][3]["content"] = json.dumps({"output": "historical", "reference_patch": "secret"})
        with self.assertRaises(ValueError):
            convert_episode(candidate, "ADK")

    def test_rejects_unsupported_or_unsafe_completion_commands(self):
        commands = [f"echo {SENTINEL}; cat patch.txt", f"echo {SENTINEL} && rm patch.txt",
                    f"echo {SENTINEL} && cat /tmp/patch.txt", f"echo {SENTINEL} > patch.txt",
                    f"echo {SENTINEL} && cat patch.txt && echo next", f"echo\n{SENTINEL}",
                    "git diff"]
        for command in commands:
            with self.subTest(command=command):
                candidate = episode()
                candidate["messages"][-1] = action(command, "finish")
                with self.assertRaises(ValueError):
                    convert_episode(candidate, "ADK")

    def test_rejects_malformed_protocol_and_nonresolved_sources(self):
        mutations = [
            lambda x: x["source"].update(resolved=False),
            lambda x: x["source"].update(resolved=1),
            lambda x: x["source"].update(dataset_id="unsupported/source"),
            lambda x: x["source"].update(task_text=""),
            lambda x: x["messages"].pop(0),
            lambda x: x["messages"][1].update(role="assistant"),
            lambda x: x["messages"][2].update(role=[]),
            lambda x: x["messages"][2]["tool_calls"][0]["function"].update(name="python"),
            lambda x: x["messages"][2]["tool_calls"].append(deepcopy(x["messages"][2]["tool_calls"][0])),
            lambda x: x["messages"][2]["tool_calls"][0]["function"].update(arguments='{"command":"ls"}'),
            lambda x: x["messages"][2]["tool_calls"][0]["function"].update(arguments={"command": 3}),
            lambda x: x["messages"][2]["tool_calls"][0]["function"]["arguments"].update(hidden="secret"),
            lambda x: x["messages"][3].update(tool_call_id="wrong"),
            lambda x: x["messages"][3].update(tool_call_ids=["wrong"]),
            lambda x: x["messages"][3].update(name="other"),
            lambda x: x["messages"].pop(3),
            lambda x: x["messages"][-1]["tool_calls"][0].update(id="call-1"),
            lambda x: x["messages"].append(action("echo next", "extra")),
            lambda x: x["messages"].append({"role": "tool", "content": "command failed"}),
            lambda x: x["messages"][2].update(content={"text": "unsupported"}),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                candidate = episode()
                mutate(candidate)
                with self.assertRaises(ValueError):
                    convert_episode(candidate, "ADK")

    def test_bad_top_level_values_raise_value_error(self):
        for value in (None, [], {}, {"source": []}, {"source": {"resolved": True}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                convert_episode(value, "ADK")
        with self.assertRaises(ValueError):
            convert_episode(episode(), "")


if __name__ == "__main__":
    unittest.main()
