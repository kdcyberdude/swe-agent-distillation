"""Default-off, bounded scalar cancellation audit of three earned coordinates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
PREFIX = "baseline32k-fa4-sm120-mask-cancellation-"
COST = HERE / (PREFIX + "cost-v1.json")
OUTPUT = HERE / (PREFIX + "CPU-v1.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def bf16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def round_bf16(value):
    # Round binary32 to BF16, nearest with ties to even. Inputs here are finite.
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return bf16(((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF)


def timeout(signum, frame):
    raise TimeoutError("Predeclared30-second CPU budget")


def run():
    began = time.monotonic()
    cost = json.loads(COST.read_text())
    assert os.sched_getaffinity(0) == {43}
    limit = cost["limits"]
    resource.setrlimit(resource.RLIMIT_AS, (limit["host_RAM_bytes"], limit["host_RAM_bytes"]))
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(limit["wall_seconds"])
    assert round_bf16(1.00390625) == 1.0
    assert round_bf16(1.01171875) == 1.015625
    prep_path = HERE / "baseline32k-fa4-sm120-mask-PREP-v1.json"
    old_path = HERE / "baseline32k-small-sft-fa4-local32k-root-review-v1.json"
    result_path = HERE.parents[1] / "results/training_perf/gpu_queue/jobs" / (
        "baseline32k-small-SFT-FA4-private-mask-pad32-SM120-v1/worker/fa4-local32k.result.json")
    assert digest(prep_path) == "e112914221f260e845726747ac39678f8b5a5b121ddd86936f9935bdaaf14983"
    prep, earned = json.loads(prep_path.read_text()), json.loads(old_path.read_text())
    actual = json.loads(result_path.read_text())
    meta_path = Path(prep["fixture_manifest"]["path"])
    assert digest(meta_path) == prep["fixture_manifest"]["sha256"]
    meta = json.loads(meta_path.read_text())
    assert (meta["window"], meta["scale"], meta["dimension"], meta["groups"]) == (512, 1.0, 256, 8)
    payload = Path(prep["fixture_payload"]["path"])
    assert not payload.is_symlink()
    expected = earned["fixture_stable_stat"][str(payload)]
    assert stable(payload.stat()) == expected
    assert earned["fixture_payload_sha256"][str(payload)] == prep["represented_payload_sha256"]
    segments, read_bytes = [], 0
    with payload.open("rb") as stream:
        assert stable(os.fstat(stream.fileno())) == expected

        def read(offset, length, label):
            nonlocal read_bytes
            assert 0 <= offset <= expected[2] and offset + length <= expected[2]
            if length < 0 or read_bytes + length > limit["total_payload_and_header_bytes_read_max"]:
                raise ValueError("Selected-read byte budget exceeded")
            data = os.pread(stream.fileno(), length, offset)
            read_bytes += len(data)
            assert len(data) == length
            segments.append(dict(label=label, offset=offset, bytes=length,
                                 SHA256=hashlib.sha256(data).hexdigest()))
            return data

        header_length = struct.unpack("<Q", read(0, 8, "header length"))[0]
        header = json.loads(read(8, header_length, "header"))
        assert {k: v for k, v in header.items() if k != "__metadata__"} == prep["fixture_header"]
        start = 8 + header_length
        q_offset, k_offset, v_offset = (start + header[n]["data_offsets"][0] for n in ("query", "key", "value"))
        positions = cost["positions"]
        maximum_query = max(p["query"] for p in positions)
        raw_keys = read(k_offset, (maximum_query + 1) * 256 * 2, "K rows0..57")
        bits = list(struct.iter_unpack("<H", raw_keys))
        keys = [[bf16(bits[row * 256 + col][0]) for col in range(256)] for row in range(maximum_query + 1)]
        values = [bf16(struct.unpack("<H", read(v_offset + (row * 256 + 74) * 2, 2, "V channel74 row" + str(row)))[0])
                  for row in range(maximum_query + 1)]
        rms = actual["comparisons_to_FP32"]["native"]["Y"]["reference_RMS"]
        policy = actual["policy"]["coordinate_bound"]["Y"]
        rows = []
        for position in positions:
            q, head = position["query"], position["head"]
            assert position["channel"] == 74
            flat = (head * 32212 + q) * 256
            raw_q = read(q_offset + flat * 2, 512, "Q query" + str(q) + " head" + str(head))
            query = [bf16(b[0]) for b in struct.iter_unpack("<H", raw_q)]
            left = max(0, q - meta["window"] + 1)
            assert all(math.isfinite(x) for x in query + values[left:q + 1])
            scores = [math.fsum(x * y for x, y in zip(query, keys[k])) * meta["scale"] for k in range(left, q + 1)]
            assert all(math.isfinite(x) for x in scores)
            exps = [math.exp(x - max(scores)) for x in scores]
            probabilities = [x / math.fsum(exps) for x in exps]
            terms = [p * v for p, v in zip(probabilities, values[left:q + 1])]
            y = math.fsum(terms)
            total_abs = math.fsum(abs(x) for x in terms)
            rounded_p = [round_bf16(p) for p in probabilities]
            modeled_y = math.fsum(p * v for p, v in zip(rounded_p, values[left:q + 1]))
            normalized_y = modeled_y / math.fsum(rounded_p)
            bound_scale = policy["reference_absolute_factor"] * abs(y) + policy["reference_RMS_factor"] * rms
            quantization_only = round_bf16(y)
            rows.append(dict(position=position, allowed_key_range=[left, q], score_range=[min(scores), max(scores)],
                scalar_binary64_Y=y, sum_absolute_probability_value_terms=total_abs,
                cancellation_condition=total_abs / abs(y) if y else None,
                positive_term_sum=math.fsum(t for t in terms if t > 0),
                negative_term_sum=math.fsum(t for t in terms if t < 0),
                maximum_probability=max(probabilities), probability_mass_rounded_BF16=math.fsum(rounded_p),
                BF16_probability_model_Y=modeled_y, BF16_probability_model_absolute_error=abs(modeled_y - y),
                BF16_probability_model_Y_then_output_BF16=round_bf16(modeled_y),
                BF16_probability_model_renormalized_Y=normalized_y,
                BF16_output_rounding_only_Y=quantization_only,
                BF16_output_rounding_only_absolute_error=abs(quantization_only - y),
                original_coordinate_bound_scale_using_scalar_Y=bound_scale,
                BF16_probability_model_error_over_original_bound_scale=abs(modeled_y - y) / bound_scale,
                actual_native_Y=None, actual_candidate_Y=None, actual_FP32_oracle_Y_at_position=None,
                actual_coordinate_error_or_pass=None))
        assert stable(os.fstat(stream.fileno())) == expected
    assert stable(payload.stat()) == expected
    signal.alarm(0)
    return dict(schema="baseline32k_fa4_sm120_mask_cancellation_CPU_v1", status="diagnostic_completed",
        observed_UTC=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - began,
        CPU_affinity=[43], retained_full_payload_SHA256=prep["represented_payload_sha256"],
        full_payload_hash_repeated=False, stable_stat=expected, actual_payload_and_header_bytes_read=read_bytes,
        partial_read_segments=segments, source_sha256={str(p): digest(p) for p in (Path(__file__), COST, prep_path, old_path, meta_path, result_path)},
        positions=rows, probability_rounding_model="Round fully normalized scalar binary64 probabilities to BF16 without online tile scaling. Explicit sensitivity model; not an emulation or measurement of native/FA4 kernels.",
        reference_scope="Scalar binary64 diagnostic on exactly represented BF16 Q/K/V. Original FP32 oracle, represented incoming and qualification gates unchanged.",
        captured_output_relation="No captured output bytes read. Actual native/candidate failure values are not retained or independently established.",
        operation_numerical_qualified=False, pilot_training_quality_qualified=False, broader_quality_qualified=False,
        GPU_calls=0, framework_imports=False, model_loads=False, admission_or_dispatch=False, automatic_GPU_followup=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    if not parser.parse_args().run:
        print(json.dumps(dict(default_off=True, payload_reads=0, GPU_calls=0)))
    else:
        assert not OUTPUT.exists()
        result = run()
        data = json.dumps(result, indent=2) + "\n"
        assert len(data.encode()) <= json.loads(COST.read_text())["limits"]["output_bytes_max"]
        OUTPUT.write_text(data)
        print(json.dumps(dict(status=result["status"], output=str(OUTPUT), SHA256=digest(OUTPUT),
                             seconds=result["seconds"], payload_bytes=result["actual_payload_and_header_bytes_read"],
                             conditions=[r["cancellation_condition"] for r in result["positions"]],
                             modeled_error_ratios=[r["BF16_probability_model_error_over_original_bound_scale"] for r in result["positions"]])))
