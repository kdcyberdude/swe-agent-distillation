"""Optional cheap reward from the existing, completed task verification run.

This runs on the host after the episode. Never put the verifier log or its
hidden test names into an acting model's prompt.
"""

import re


_SUMMARY = re.compile(r"(?m)^(?:=+\s*)?(.+?)\s+in\s+\d+(?:\.\d+)?s(?:\s+=+)?\s*$")
_COUNT = re.compile(r"\b(\d+)\s+(passed|failed|errors?)\b")


def reward(result: dict, pytest_log: str | None = None) -> dict:
    """Return verifier-led reward; raise on an incomplete/invalid grade.

    Success is 1. A completed failing pytest run receives at most 0.2 from
    its passing-test fraction. If counts are unavailable, use binary 0 and
    report that fact. A patch-apply failure is a task failure with reward 0.
    """
    if result.get("status") != "complete":
        raise ValueError("episode has no completed verifier result")
    verification = result.get("verification")
    if not isinstance(verification, dict) or type(verification.get("resolved")) is not bool:
        raise ValueError("verifier Boolean is missing")
    if not result.get("grader_version") or not result.get("grader_image_id"):
        raise ValueError("grader identity is missing")
    source = f"grader:{result['grader_version']}:{result['grader_image_id']}:graded_v0"
    if verification["resolved"]:
        if verification.get("pytest_exit_code") != 0 or verification.get("failure_stage") is not None:
            raise ValueError("successful grade contradicts verifier exit")
        return {"reward": 1.0, "source": source, "partial_available": False}
    stage = verification.get("failure_stage")
    if stage == "agent_patch_apply":
        return {"reward": 0.0, "source": source, "partial_available": False}
    if stage != "pytest" or verification.get("pytest_exit_code") != 1:
        raise ValueError("grade may be an infrastructure failure")
    matches = _SUMMARY.findall(pytest_log or "")
    counts = dict((kind, int(number)) for number, kind in _COUNT.findall(matches[-1])) if matches else {}
    passed = counts.get("passed", 0)
    failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    if failed < 1:
        return {"reward": 0.0, "source": source, "partial_available": False}
    return {"reward": 0.2 * passed / (passed + failed), "source": source,
            "partial_available": True, "passed": passed, "failed_or_error": failed}
