"""CPU-only OpenScience adapter contract for the frozen stage-one cohort.

This module prepares a pinned, isolated episode and can exercise the existing
runner through a fake transport. Real execution is deliberately gated: there
is no reviewed network-none model transport or installed runtime yet.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit


LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
VENDOR = LAB / "vendor/openscience"
SOURCE_REVISION = "f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58"
COHORT_SHA256 = "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9"
MANIFEST_SHA256 = "01e36efb9fbcf9078ccedc987e183e67739eafca426600a77a8eefd9017bdcc2"
ADAPTER_VERSION = 1
DENIED = ("webfetch", "websearch", "network", "atlas", "compute_job", "modal",
          "provider_compute", "remote_compute", "mcp", "task", "external_directory",
          "environment_mutation", "generate_image", "codesearch", "research_search",
          "literature", "recall", "python", "question")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness_module():
    spec = importlib.util.spec_from_file_location("benchmark_run_one", ROOT / "benchmarks/run_one.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load benchmark runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_local_url(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port
            or parsed.path.rstrip("/") != "/v1" or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise ValueError("Model endpoint must be http://127.0.0.1:PORT/v1")
    return value.rstrip("/")


def frozen_task(instance_id: str) -> dict:
    cohort_path = LAB / "cohorts_v1.json"
    manifest_path = ROOT / "benchmarks/focused_tasks.json"
    if sha256(cohort_path) != COHORT_SHA256 or sha256(manifest_path) != MANIFEST_SHA256:
        raise ValueError("Frozen cohort or focused manifest changed")
    cohort = json.loads(cohort_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    first24 = [row["instance_id"] for row in manifest["tasks"][:24]]
    if first24 != cohort["stage_one_24"] or instance_id not in first24:
        raise ValueError("Task is not in the frozen first 24")
    return harness_module().load_task(instance_id)


def validate(args: argparse.Namespace) -> dict:
    task = frozen_task(args.instance)
    source = subprocess.run(["git", "rev-parse", "HEAD"], cwd=VENDOR,
                            capture_output=True, text=True, check=True).stdout.strip()
    if source != SOURCE_REVISION:
        raise ValueError("OpenScience source revision changed")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.model):
        raise ValueError("Invalid local model alias")
    if not (1024 <= args.context <= 2_097_152 and 512 <= args.max_output <= args.context // 2):
        raise ValueError("Invalid context or output limit")
    if not (1 <= args.steps <= 100 and 1 <= args.deadline <= 14400):
        raise ValueError("Invalid step or episode limit")
    if args.seed is not None or args.temperature != 0 or args.top_p != 1:
        raise ValueError("OpenScience sampling controls are unverified; v1 pins temperature=0, top_p=1")
    endpoint = checked_local_url(args.base_url)
    runtime = args.runtime.resolve(strict=True)
    if (LAB / "runtime").resolve() not in runtime.parents or not runtime.is_file():
        raise ValueError("Runtime must be an executable under lab/runtime")
    if not (runtime.stat().st_mode & 0o111) or sha256(runtime) != args.runtime_sha256.lower():
        raise ValueError("Runtime is not executable or its SHA256 does not match")
    if not re.fullmatch(r"[0-9a-f]{64}", args.runtime_sha256.lower()):
        raise ValueError("Invalid runtime SHA256")
    server = json.loads(args.server_config.read_text())
    if not isinstance(server, dict):
        raise ValueError("Server config must be a JSON object")
    out = args.output_dir.resolve()
    if LAB not in out.parents or out.exists():
        raise ValueError("Output must be a new directory under the OpenScience lab")
    return {"adapter_version": ADAPTER_VERSION, "instance_id": args.instance,
            "repo": task["repo"], "base_commit": task["base_commit"],
            "model": args.model, "model_endpoint": endpoint,
            "runtime_path": str(runtime), "runtime_sha256": sha256(runtime),
            "source_revision": source, "cohort_sha256": COHORT_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
            "server_config_path": str(args.server_config.resolve()),
            "server_config_sha256": sha256(args.server_config),
            "grader_version": harness_module().GRADER_VERSION,
            "context": args.context, "max_output": args.max_output,
            "steps": args.steps, "deadline": args.deadline,
            "temperature": 0, "top_p": 1, "seed": None,
            "output_dir": str(out)}


def config_for(plan: dict, container_model_url: str) -> dict:
    # Only a reviewed network-none transport may provide this URL. The CLI
    # rejects host networking independently of OpenScience permission rules.
    url = checked_local_url(container_model_url)
    model = plan["model"]
    return {
        "model": f"local/{model}",
        "provider": {"local": {"name": "Isolated local model", "npm": "@ai-sdk/openai-compatible",
                               "api": url, "options": {"baseURL": url, "apiKey": "local-placeholder"},
                               "models": {model: {"name": model, "tool_call": True,
                                                  "reasoning": False, "temperature": True,
                                                  "cost": {"input": 0, "output": 0},
                                                  "limit": {"context": plan["context"],
                                                            "output": plan["max_output"]}}}}},
        "agent": {"research": {"steps": plan["steps"]}},
        "permission": {"*": "deny", "bash": "allow", "read": "allow", "edit": "allow",
                       "write": "allow", "glob": "allow", "grep": "allow", "list": "allow",
                       "apply_patch": "allow", **{name: "deny" for name in DENIED}},
        "mcp": {}, "plugin": [], "formatter": False, "lsp": False,
    }


def isolated_env() -> dict[str, str]:
    """Literal container environment; never inherit host provider credentials."""
    result = {"HOME": "/agent_home", "XDG_CONFIG_HOME": "/agent_home/config",
              "XDG_DATA_HOME": "/agent_home/data", "XDG_CACHE_HOME": "/agent_home/cache",
              "OPENSCIENCE_CONFIG_DIR": "/agent_home/config",
              "OPENSCIENCE_DATA_DIR": "/agent_home/data", "HF_HUB_OFFLINE": "1",
              "PIP_NO_INDEX": "1"}
    for name in ("OPENSCIENCE_DISABLE_PROJECT_CONFIG", "OPENSCIENCE_DISABLE_AUTOUPDATE",
                 "OPENSCIENCE_DISABLE_CLAUDE_CODE_PROMPT", "OPENSCIENCE_DISABLE_DEFAULT_PLUGINS",
                 "OPENSCIENCE_DISABLE_MODELS_FETCH", "OPENSCIENCE_DISABLE_LSP_DOWNLOAD"):
        result[name] = "1"
    return result


def cli_argv(plan: dict, prompt: str) -> list[str]:
    return ["/opt/openscience/openscience", "run", "--model", f"local/{plan['model']}",
            "--workspace", "project", "--format", "json", "--auto-approve",
            "--delegation", "off", "--deadline", str(plan["deadline"]), "--", prompt]


def parse_done(events_path: Path) -> dict:
    done = None
    with events_path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("type") == "done":
                done = event
    if not done or done.get("status") != "completed" or done.get("exitCode") != 0 or done.get("children"):
        raise ValueError("Missing, failed, or delegated OpenScience terminal event")
    return done


def plan_episode(args: argparse.Namespace) -> dict:
    """Fail closed before any workspace, telemetry, Docker, or model action."""
    return validate(args)


def run_with_qualified_transport(plan: dict, task: dict, transport, harness=None) -> dict:
    """Exercise the benchmark contract with an injected, reviewed transport.

    No production transport ships in v1. The transport must isolate the agent
    in the existing image with network=none and implement run/close. Hidden
    tests are passed only to the existing verifier after close succeeds.
    """
    if getattr(transport, "network_mode", None) != "none":
        raise ValueError("Agent transport must use Docker network=none")
    harness = harness or harness_module()
    out = Path(plan["output_dir"])
    if out.exists():
        raise ValueError("Output directory already exists")
    out.mkdir(parents=True)
    config_dir = out / "private/config"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "openscience.json"
    config_path.write_text(json.dumps(config_for(plan, transport.container_model_url), indent=2))
    result_config_hash = sha256(config_path)
    server_config_path = plan.get("server_config_path")
    if server_config_path:
        shutil.copyfile(server_config_path, out / "server_config.json")
    telemetry = None
    closed = False
    started = time.monotonic()
    result = {"status": "running", **plan, "config_sha256": result_config_hash,
              "cleanup": {}}
    try:
        workspace = harness.start_workspace(task, out)
        result["snapshot_head"] = harness.command(["git", "rev-parse", "HEAD"], cwd=workspace).stdout.strip()
        telemetry, telemetry_url = harness.start_telemetry_proxy(
            plan["model_endpoint"], out,
            {"task_id": plan["instance_id"], "model": plan["model"],
             "harness": "openscience", "harness_version": SOURCE_REVISION,
             "server_config_sha256": plan["server_config_sha256"]})
        # Only these inputs enter the acting sandbox. The task's test_patch is
        # never passed to transport and is never mounted with the workspace.
        agent = transport.run(workspace=workspace, image=harness.IMAGE,
                              docker_args=harness.docker_args(workspace, network="none"),
                              prompt=harness.cli_prompt(task), telemetry_url=telemetry_url,
                              env=isolated_env(), plan=plan, output_dir=out,
                              config_path=config_path,
                              argv=cli_argv(plan, harness.cli_prompt(task)))
        result["agent"] = agent
        transport.close()
        closed = True
        result["cleanup"]["agent_closed"] = True
        if agent.get("exit_code") != 0:
            raise RuntimeError("OpenScience CLI exited nonzero")
        result["done"] = parse_done(out / "events.jsonl")
        patch = harness.collect_patch(workspace)
        (out / "agent.patch").write_text(patch)
        result["patch_sha256"] = sha256(out / "agent.patch")
        result["verification"] = harness.verify(task, patch, out)
        result["status"] = "complete"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if not closed:
            try:
                transport.close()
                result["cleanup"]["agent_closed"] = True
            except Exception as exc:
                result["cleanup"]["agent_close_error"] = str(exc)
        if telemetry is not None:
            harness.stop_telemetry_proxy(telemetry)
            result["cleanup"]["telemetry_stopped"] = True
        telemetry_path = out / "llm_requests.jsonl"
        if telemetry_path.exists():
            result["telemetry"] = harness.summarize_telemetry(telemetry_path)
        result["elapsed_seconds"] = time.monotonic() - started
        (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--max-output", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--deadline", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = plan_episode(args)
    if args.execute:
        parser.error("Real execution is gated: no reviewed network-none model transport/runtime protocol gate")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
