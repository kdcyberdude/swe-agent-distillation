"""Opt-in replay of frozen ReSum summary requests against a separate vLLM server."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from resum_context import SUMMARY_RETRY_INSTRUCTION, validated_summary


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "benchmarks/results/resum/resum-native32k-fidelity-ledger-v1"
RUN = ARCHIVE / "summary32k/httpx_3672"
EXPECTED_MANIFEST_SHA = "65c2880c8a1cdde4b8bc7bc2d292ef6ff01eafa71f77f38e177344b363ea1793"
EXPECTED_SOURCE_CODE_SHA = "3cf33a4d7ff1f5b10d146ce56dba31752679b2d7f33cccb944aa3373c95a9941"
EXPECTED_SERVER_SHA = "b9fc47fc9696f005fdf21a2efab5812b5c90a80cccf3e9b479fa58077c0eb1f7"
EXPECTED_RECORD_SHA = {
    90: "3e3dcd99cbfb09fba8d969e9f5e01e9b3674288cd39b7475df4447d872800c1a",
    94: "509327b2e93ff7332dd542ba2cf3c4fd34ec784d924c82981e51220f43b42156",
}
EXPECTED_PREFIX_SHA = {
    90: "9a8a2fd9e33cc67203178a0040525186e9c711233cb5964ed1ea5ca92cdabf10",
    94: "303b5563b7bc5f08b0a291983dca9736ea89609b9f022f01d2df1354fdfcbec4",
}
def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def archived_request(source_end: int, archive: Path = ARCHIVE) -> tuple[dict, list[dict], dict]:
    if source_end not in EXPECTED_RECORD_SHA:
        raise ValueError("Only frozen source_end 90 and 94 are supported")
    run = archive / "summary32k/httpx_3672"
    manifest_path = archive / "manifest.json"
    if sha(manifest_path) != EXPECTED_MANIFEST_SHA:
        raise ValueError("Frozen manifest SHA differs")
    manifest = json.loads(manifest_path.read_text())
    if manifest["code_sha256"]["benchmarks/resum_context.py"] != EXPECTED_SOURCE_CODE_SHA:
        raise ValueError("Frozen resum_context.py provenance differs")
    result = json.loads((run / "result.json").read_text())
    server_path = run / "server_config.json"
    if (sha(server_path) != EXPECTED_SERVER_SHA or
            sha(server_path) != result["server_config_sha256"] or
            sha(archive / "server_config_5090.json") != EXPECTED_SERVER_SHA):
        raise ValueError("Frozen server configuration SHA differs")
    if (result["instance_id"] != "httpx_3672" or result["context_window"] != 32768 or
            result["history_mode"] != "summary" or manifest["plan"]["server_context"] != 32768):
        raise ValueError("Frozen run metadata differs")
    candidates = [json.loads(line) for line in (run / "context_requests.jsonl").read_text().splitlines()
                  if line.strip()]
    matches = [item for item in candidates if item.get("kind") == "summary"
               and item.get("source_end") == source_end and item.get("attempt") == 1]
    if len(matches) != 1 or digest(matches[0]) != EXPECTED_RECORD_SHA[source_end]:
        raise ValueError("Frozen summary request SHA differs")
    record = matches[0]
    if (record["input_tokens"] + record["max_tokens"] > 32768 - 256 or
            record["served_model"] != result["summary_model_alias"] or
            record["checkpoint_id"] != result["model_revision"]):
        raise ValueError("Frozen summary request metadata differs")
    messages = json.loads((run / "trajectory.json").read_text())["messages"]
    if digest(messages[:source_end]) != EXPECTED_PREFIX_SHA[source_end]:
        raise ValueError("Frozen trajectory prefix SHA differs")
    return record, messages[:source_end], result


def validation_error(content: str | None, finish_reason: str | None, entries: list[dict]) -> str | None:
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason=finish_reason)])
    try:
        validated_summary(response, entries)
    except RuntimeError as error:
        return str(error)
    return None


def request_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800 if payload and url.endswith("/chat/completions") else 120) as response:
        return json.load(response)


def check_target(base_url: str, server_config: Path, model: str) -> dict:
    url = urlparse(base_url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost") or url.path.rstrip("/") != "/v1":
        raise ValueError("Replay requires a local http://127.0.0.1:PORT/v1 server")
    config = json.loads(server_config.read_text())
    argv = config["argv"]
    def option(name: str) -> str:
        return argv[argv.index(name) + 1]
    source_config = json.loads((ARCHIVE / "server_config_5090.json").read_text())
    if (int(option("--max-model-len")) != 32768 or option("--served-model-name") != model or
            config.get("model_path") != source_config.get("model_path") or
            argv[argv.index("serve") + 1] != source_config["model_path"] or
            int(option("--port")) != url.port or option("--host") not in ("127.0.0.1", "localhost")):
        raise ValueError("Target server configuration must specify the local 32768 context QAT model")
    cards = request_json(base_url.rstrip("/") + "/models")["data"]
    matches = [card for card in cards if card.get("id") == model]
    if len(matches) != 1 or matches[0].get("max_model_len") != 32768:
        raise ValueError("Running server /v1/models does not report the QAT model at 32768")
    return matches[0]


def replay(source_end: int, base_url: str, server_config: Path, output_dir: Path,
           *, archive: Path = ARCHIVE) -> dict:
    record, source, result = archived_request(source_end, archive)
    if "entries" not in inspect.signature(validated_summary).parameters:
        raise RuntimeError("Apply the summary timeout guard before replaying")
    if output_dir.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Replay output must be outside the frozen archive")
    model = record["served_model"]
    card = check_target(base_url, server_config, model)
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {"source_end": source_end, "source_record_sha256": digest(record),
              "source_manifest_sha256": EXPECTED_MANIFEST_SHA,
              "source_code_sha256": EXPECTED_SOURCE_CODE_SHA,
              "source_server_config_sha256": EXPECTED_SERVER_SHA,
              "target_server_config_sha256": sha(server_config), "target_model_card": card,
              "base_url": base_url, "attempts": []}
    (output_dir / "source_request.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    entries = source[90:source_end] if source_end == 94 else source[78:source_end]
    for attempt in (1, 2):
        prompt = record["messages"] if attempt == 1 else record["messages"] + [
            {"role": "user", "content": SUMMARY_RETRY_INSTRUCTION}]
        count = int(request_json(base_url.removesuffix("/v1") + "/tokenize",
                                 {"model": model, "messages": prompt,
                                  "chat_template_kwargs": {"enable_thinking": False}})["count"])
        if count + record["max_tokens"] > 32768 - 256:
            raise ValueError(f"Attempt {attempt} exceeds 32768 context with 256 token margin")
        body = {"model": model, "messages": prompt, "max_tokens": record["max_tokens"],
                "temperature": result["sampling"]["temperature"],
                "top_p": result["sampling"]["top_p"], "seed": result["sampling"]["seed"],
                "chat_template_kwargs": {"enable_thinking": False}}
        response = request_json(base_url.rstrip("/") + "/chat/completions", body)
        choice = response["choices"][0]
        error = validation_error(choice["message"].get("content"), choice.get("finish_reason"), entries)
        attempt_record = {"attempt": attempt, "messages": prompt, "input_tokens": count,
                          "request": body, "response": response, "valid": error is None, "error": error}
        (output_dir / f"attempt_{attempt}.json").write_text(json.dumps(attempt_record, indent=2,
                                                                      ensure_ascii=False))
        report["attempts"].append({"attempt": attempt, "input_tokens": count,
                                   "output_tokens": (response.get("usage") or {}).get("completion_tokens"),
                                   "valid": error is None, "error": error})
        (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        if error is None:
            return report
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-end", type=int, choices=(90, 94), default=90)
    parser.add_argument("--execute", action="store_true", help="Send prompts to the separate server")
    parser.add_argument("--base-url", help="Target local vLLM URL ending in /v1")
    parser.add_argument("--server-config", type=Path, help="Target server startup snapshot")
    parser.add_argument("--output-dir", type=Path, help="New replay output directory")
    args = parser.parse_args()
    record, _, _ = archived_request(args.source_end)
    if not args.execute:
        print(json.dumps({"source_end": args.source_end, "request_sha256": digest(record),
                          "input_tokens": record["input_tokens"], "max_tokens": record["max_tokens"],
                          "status": "archive verified; no server request sent"}, indent=2))
        return
    if not all((args.base_url, args.server_config, args.output_dir)):
        parser.error("--execute requires --base-url, --server-config, and --output-dir")
    print(json.dumps(replay(args.source_end, args.base_url, args.server_config, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
