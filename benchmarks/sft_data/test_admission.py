"""Focused checks for the SFT evaluation boundary."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from admission import admit_records, protected_index, rejection_reason, external_rejection_reason


TASK = {"instance_id": "fastapi_5077", "repo": "fastapi/fastapi",
        "base_commit": "a" * 40, "problem_statement": "Fix async response\nDetails here",
        "patch": "diff --git a/fastapi/routing.py b/fastapi/routing.py\n+fix"}
PROTECTED = protected_index([TASK], [TASK["instance_id"]])


def row(**updates):
    source = {"dataset_id": "example/SWE", "revision": "b" * 40,
              "record_id": "sample-1", "repo": "fastapi/fastapi",
              "task_text": "Improve dependency cache", "instance_id": "fastapi_9000"}
    source.update(updates)
    return {"source": source, "messages": [{"role": "user", "content": "Fix it"}]}


class AdmissionTest(unittest.TestCase):
    def test_external_distillation_rejects_different_tasks_in_eval_repositories_and_forks(self):
        for repo in ('fastapi/fastapi','tiangolo/fastapi','https://github.com/fork/FastAPI.git',
                     'https://github.com/fork/FastAPI.git/','https://github.com/fork/FastAPI.git?source=fixture'):
            candidate=row(repo=repo)
            self.assertIsNone(rejection_reason(candidate,PROTECTED))
            self.assertEqual(external_rejection_reason(candidate,PROTECTED),'eval_repository')
        self.assertIsNone(external_rejection_reason(row(repo='outside/project'),PROTECTED))
        self.assertEqual(external_rejection_reason(row(instance_id='fastapi_5077'),PROTECTED),'eval_instance_id')

    def test_protected_variants(self):
        cases = [
            (row(instance_id="fastapi_5077"), "eval_instance_id"),
            (row(instance_id="fastapi__fastapi-5077"), "eval_issue_or_pr_number"),
            (row(repo="tiangolo/fastapi", instance_id="fastapi__fastapi-5077"),
             "eval_issue_or_pr_number"),
            (row(instance_id="", pr_url="https://github.com/fastapi/fastapi/pull/5077"),
             "eval_issue_or_pr_number"),
            (row(repo="other/project", instance_id="other-1",
                 pr_url="https://github.com/fastapi/fastapi/pull/5077"),
             "eval_issue_or_pr_number"),
            (row(base_commit="a" * 40), "eval_base_commit"),
            (row(task_text="Fix async response\nDetails here"), "eval_issue_text"),
            (row(task_text="Fix async response"), "eval_issue_title"),
            (row(patch=TASK["patch"]), "eval_reference_patch"),
        ]
        for candidate, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(rejection_reason(candidate, PROTECTED), reason)

    def test_missing_identity_and_unpinned_revision(self):
        self.assertEqual(rejection_reason([], PROTECTED), "invalid_record")
        self.assertEqual(rejection_reason(row(instance_id=""), PROTECTED),
                         "unknown_identity_in_eval_repo")
        self.assertEqual(rejection_reason(row(revision="main"), PROTECTED),
                         "unpinned_revision")

    def test_eval_id_inside_transcript_is_rejected(self):
        candidate = row()
        candidate["messages"][0]["content"] = "Avoid fastapi_5077"
        self.assertEqual(rejection_reason(candidate, PROTECTED),
                         "eval_instance_id_in_messages")

    def test_full_eval_prompt_inside_transcript_is_rejected(self):
        protected_task = TASK | {"problem_statement": "This is a long and specific issue about a response handler "
                                 "dropping a particular header during an asynchronous request."}
        index = protected_index([protected_task], [TASK["instance_id"]])
        candidate = row()
        candidate["messages"][0]["content"] = protected_task["problem_statement"]
        self.assertEqual(rejection_reason(candidate, index), "eval_issue_text_in_messages")

    def test_assistant_tool_call_can_have_null_content(self):
        candidate = row()
        candidate["messages"].append({"role": "assistant", "content": None,
                                      "tool_calls": [{"id": "call-1"}]})
        self.assertIsNone(rejection_reason(candidate, PROTECTED))

    def test_duplicate_trajectory_and_grouped_split(self):
        first = row(record_id="one")
        second = row(record_id="two")
        duplicate = row(record_id="one")
        train, val, report = admit_records([first, second, duplicate], PROTECTED,
                                           validation_fraction=0.5)
        self.assertEqual(len(train) * len(val), 0)
        self.assertEqual(len(train) + len(val), 2)
        self.assertEqual(report["rejection_counts"], {"duplicate_source_record": 1})

    def test_different_issues_in_one_repository_share_split(self):
        first = row(repo="other/project", record_id="one", task_text="First issue")
        second = row(repo="other/project", record_id="two", task_text="Second issue")
        train, val, _ = admit_records([first, second], PROTECTED, validation_fraction=0.5)
        self.assertEqual(len(train) * len(val), 0)


if __name__ == "__main__":
    unittest.main()
