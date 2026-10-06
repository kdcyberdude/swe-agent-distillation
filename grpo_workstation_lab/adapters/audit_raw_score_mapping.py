"""Independently verify the saved v3 HTTP token-score alignment (CPU only)."""

import hashlib
import json
from pathlib import Path
import struct


LAB = Path(__file__).resolve().parents[1]
CAPTURE = LAB / "experiments/APV3FIRST5090ZERO0/capture"
REPLAY = LAB / "experiments/APV3FIRSTREPLAY0"
OUTPUT = LAB / "experiments/APV3RAWMAP0"
RESPONSE_SHA = "8026a3726c35ccae77558e993c208f7d6782158a90424d776451fa547af5c8b7"
CAPTURE_SHA = "2f41fe1405bf30f07aa3268fac41ba4680eb76147c44ef05da58b3f81302b3d2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bits(value):
    return struct.pack("!d", value)


def main():
    response_path = CAPTURE / "action.response.body"
    capture_path = CAPTURE / "action_capture.json"
    assert sha(response_path) == RESPONSE_SHA
    assert sha(capture_path) == CAPTURE_SHA
    response = json.loads(response_path.read_text())
    capture = json.loads(capture_path.read_text())
    choice = response["choices"][0]
    ids = choice["token_ids"]
    rows = choice["logprobs"]["content"]
    original = capture["action"]
    assert len(ids) == len(rows) == len(original["generated_token_ids"]) == 183
    triples = []
    for index, (token_id, row) in enumerate(zip(ids, rows)):
        raw_token = row["token"]
        assert raw_token.startswith("token_id:")
        score_token_id = int(raw_token.removeprefix("token_id:"))
        assert score_token_id == token_id == original["generated_token_ids"][index]
        score = row["logprob"]
        assert bits(score) == bits(original["selected_raw_model_logprobs"][index])
        triples.append((index, token_id, score))
    rank_matches = {}
    for rank in range(6):
        report = json.loads((REPLAY / f"rank_{rank}.json").read_text())
        server = report["comparison"]["server_raw_logprobs"]
        assert len(server) == len(triples)
        assert all(bits(score) == bits(server[index]) for index, _, score in triples)
        rank_matches[str(rank)] = sha(REPLAY / f"rank_{rank}.json")
    result = {
        "schema_version": 1,
        "id": "APV3RAWMAP0",
        "scope": "CPU-only independent raw response token/score alignment audit",
        "status": "pass",
        "response_body_sha256": RESPONSE_SHA,
        "action_capture_sha256": CAPTURE_SHA,
        "token_count": len(triples),
        "ordered_id_and_score_bits_match_raw_capture_and_six_rank_server_arrays": True,
        "rank_report_sha256": rank_matches,
        "diagnostic_indices": [
            {"action_index": index, "token_id": triples[index][1], "raw_score": triples[index][2]}
            for index in (88, 103, 147, 156)
        ],
        "qualified_for_optimizer": False,
    }
    OUTPUT.mkdir(exist_ok=True)
    result_path = OUTPUT / "result.json"
    if result_path.exists():
        assert json.loads(result_path.read_text()) == result, "Existing audit result differs"
    else:
        with result_path.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"id": result["id"], "status": "pass", "tokens": len(triples)}))


if __name__ == "__main__":
    main()
