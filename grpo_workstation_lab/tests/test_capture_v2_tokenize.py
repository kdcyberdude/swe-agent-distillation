"""CPU-only tests for the live capture boundary; no server is contacted."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import capture_v2_tokenize as capture_module


def fixture(directory: Path):
    request = {"model": "fixture", "messages": [{"role": "user", "content": "café"}]}
    digest = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode()).hexdigest()
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({
        "status": "awaiting_exact_server_tokenize",
        "source_sha256": {"model.safetensors.archived_sha256": capture_module.MODEL_SHA},
        "cases": [{"case_id": name, "prompt_token_ids": None,
                   "tokenize_request": request, "tokenize_request_sha256": digest}
                  for name in capture_module.IDS]}))
    config = directory / "server.json"
    config.write_text("{}")
    args = argparse.Namespace(base_url="http://127.0.0.1:8021/v1", manifest=manifest,
                              server_config=config, unit="test.service", expected_workers=3,
                              expected_gpu_uuid=["GPU-a", "GPU-b", "GPU-c"],
                              output_dir=directory / "capture", timeout=5)
    return args


def test_captures_raw_http_and_identity():
    with TemporaryDirectory() as temp:
        args = fixture(Path(temp))
        response = b'{"count":2,"tokens":[1,2],"max_model_len":65536}'
        identities = [{"unit": "test.service", "loaded_bytes_verified": False}] * 2
        with patch.object(capture_module, "snapshot", side_effect=identities), \
             patch.object(capture_module, "post", return_value=(200, response)) as post, \
             patch.object(capture_module, "compare", return_value={"status": "stable_process_configuration"}):
            path = capture_module.capture(args)
        receipt = json.loads(path.read_text())
        assert receipt["endpoint"] == "http://127.0.0.1:8021/tokenize"
        assert len(receipt["exchanges"]) == 2
        assert all(row["response_body"].encode() == response for row in receipt["exchanges"])
        assert post.call_count == 2
        assert post.call_args.args[0] == receipt["endpoint"]
        assert post.call_args.args[1] == (args.output_dir / f"{capture_module.IDS[-1]}.request.body").read_bytes()
        assert json.loads((args.output_dir / "result.json").read_text())["status"] == "captured"
        with pytest.raises(FileExistsError):
            capture_module.capture(args)


def test_non_200_preserves_failed_exchange():
    with TemporaryDirectory() as temp:
        args = fixture(Path(temp))
        with patch.object(capture_module, "snapshot", return_value={"unit": "test.service"}), \
             patch.object(capture_module, "post", return_value=(400, b'{"error":"bad"}')):
            with pytest.raises(ValueError, match="HTTP 400"):
                capture_module.capture(args)
        assert not (args.output_dir / "tokenize_capture.json").exists()
        assert (args.output_dir / f"{capture_module.IDS[0]}.response.body").read_bytes() == b'{"error":"bad"}'
        assert json.loads((args.output_dir / "partial.json").read_text())["exchanges"][0]["http_status"] == 400
        assert json.loads((args.output_dir / "result.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("base", ["https://127.0.0.1:8021/v1", "http://host:8021/v1",
                                  "http://127.0.0.1:8021/v1/tokenize",
                                  "http://127.0.0.1:8021/v1?x=y"])
def test_endpoint_requires_loopback_v1(base):
    with pytest.raises(ValueError):
        capture_module.endpoint_for(base)
