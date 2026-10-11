"""CPU-only byte geometry receipt; no framework import, runtime hook, or dispatch."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal


def main():
    assert os.sched_getaffinity(0) == {43}
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    signal.alarm(120)
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    paths = [here / "sft31-packed-layer-owner-full-v1-plan.json",
             here / "sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py",
             here / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py",
             root / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py",
             root / "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils.py",
             root / "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py"]
    sources, total = [], 0
    for path in paths:
        assert path.stat().st_size <= 2**20
        data = path.read_bytes()
        total += len(data)
        assert total <= 64 * 2**20
        sources.append({"path": str(path), "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    shapes = {stem: tuple(row["shape"]) for stem, row in
              json.loads(paths[0].read_text())["layouts"].items()}
    layers = []
    for layer in range(60):
        entries, offset = [], 0
        selected = {s: v for s, v in sorted(shapes.items()) if int(s.split(".")[3]) == layer}
        for stem, (n, k) in selected.items():
            for field, count, row_bytes in (("q", n*k//2, k//2), ("scale", n*k//16, k//16)):
                entries.append(dict(stem=stem, field=field, start=offset, bytes=count,
                                    row_bytes=row_bytes, n=n, k=k))
                offset += count
        assert offset % 6 == 0
        boundaries = []
        for rank in range(1, 6):
            boundary = rank * (offset // 6)
            item = next(x for x in entries if x["start"] <= boundary < x["start"] + x["bytes"])
            relative = boundary - item["start"]
            row, within = divmod(relative, item["row_bytes"])
            boundaries.append(dict(rank=rank, boundary=boundary, stem=item["stem"], field=item["field"],
                                   field_byte=relative, n_row=row, within_row_bytes=within,
                                   complete_N64_boundary=within == 0 and row % 64 == 0))
        prefix = f"model.language_model.layers.{layer}.self_attn."
        duplicated_k_bytes = 0 if prefix + "v_proj" in selected else (
            selected[prefix + "k_proj"][0] * selected[prefix + "k_proj"][1] * 9 // 16)
        layers.append(dict(layer=layer, raw_bytes=offset, prepared_selector_catalogue_bytes=offset+duplicated_k_bytes,
                           raw_shard_bytes=offset//6, boundaries=boundaries))
    # Same integer index construction as the installed W4A16 test reference.
    perm = []
    for i in range(32):
        local = [16*row + i//4 + 8*block for block in (0, 1)
                 for row in (2*(i%4), 2*(i%4)+1, 2*(i%4+4), 2*(i%4+4)+1)]
        for j in range(4):
            perm.extend(p+256*j for p in local)
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    perm = [perm[start+i] for start in range(0,1024,8) for i in order]
    assert sorted(perm) == list(range(1024))
    scale_perm = [i+8*j for i in range(8) for j in range(8)]
    assert sorted(scale_perm) == list(range(64))
    raw = sum(x["raw_bytes"] for x in layers)
    prepared = sum(x["prepared_selector_catalogue_bytes"] for x in layers)
    assert raw == 16473784320 and prepared == 16535715840
    assert max(x["prepared_selector_catalogue_bytes"] for x in layers) == 306561024
    result = dict(status="CPU_GEOMETRY_ONLY", dispatch=False, GPU_calls=0, framework_imports=0,
                  tensor_payload_bytes=0, CPU=43, source_bytes=total,
                  qualification=dict(numerical=False, training_quality=False, performance=False),
                  raw_bytes=raw, prepared_selector_catalogue_bytes=prepared,
                  prepared_minus_raw=prepared-raw, prepared_local_bytes=prepared//6,
                  dual_local_bytes=(raw+prepared)//6,
                  layer_examples=[layers[0],layers[5]],
                  unaligned_N64_boundary_count=sum(not b["complete_N64_boundary"] for x in layers for b in x["boundaries"]),
                  tile_permutation_bijective=True, scale_permutation_bijective=True,
                  scope="Selector catalogue is a layout capacity bound, not observed current-route prepared entries or timing.",
                  sources=sources)
    target = here / "sft31-astra-prepared-shard-reuse-resume-20261011-evidence-v1.json"
    target.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("sources",)},indent=2))


if __name__ == "__main__":
    main()
