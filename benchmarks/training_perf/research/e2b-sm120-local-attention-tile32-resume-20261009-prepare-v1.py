# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Acquire a private pinned source closure; never import CUDA/framework code."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"
COMMIT = "94e22c906678e5483fa0e9e24d8e787bc2c0ed4c"
EXPECTED = {
    "flash_attn/cute/interface.py": "13979004316b64ee92845f6701e46222044e64836b22540c9c8990a11ec77b40",
    "flash_attn/cute/flash_bwd.py": "80cb6bfb436160d73b7214529f94d28b7333c98dff75a53d20552eb33645fea2",
    "flash_attn/cute/flash_bwd_sm120.py": "ad2d802c97dbf654fd03724bcfa91702b18acec8518e5dd4a33f137ba238bf7d",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_dependencies(text, path):
    result = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module
            if node.level:
                package = path.split("/")[:-1]
                package = package[:len(package) - node.level + 1]
                module = ".".join(package + ([module] if module else []))
            names = [module] if module else []
            if module == "flash_attn.cute":
                names += ["flash_attn.cute." + alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if name and name.startswith("flash_attn."):
                if not name.startswith("flash_attn.cute"):
                    raise ValueError("Source dependency escaped CuTE: " + name)
                result.add(name.replace(".", "/") + ("/__init__.py" if name == "flash_attn.cute" else ".py"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire-sources", action="store_true")
    args = parser.parse_args()
    if not args.acquire_sources:
        print(json.dumps({"status": "DEFAULT_OFF", "framework_imports": 0, "GPU_calls": 0}))
        return
    start = time.monotonic()
    directory = HERE / (PREFIX + "private-v1")
    directory.mkdir(exist_ok=True)
    # Namespace root excludes the upstream FA2 binary-import initializer.
    (directory / "flash_attn").mkdir(exist_ok=True)
    (directory / "flash_attn/__init__.py").write_text('"""Private namespace for the pinned CuTE operation packet."""\n')
    pending = set(EXPECTED) | {"flash_attn/cute/__init__.py"}
    records = {}
    total = 0
    while pending:
        if time.monotonic() - start > 150 or len(records) >= 96:
            raise ValueError("Bounded source acquisition limit reached")
        path = sorted(pending)[0]
        pending.remove(path)
        target = directory / path
        if target.exists():
            data = target.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/Dao-AILab/flash-attention/{COMMIT}/{path}"
            with urllib.request.urlopen(url, timeout=10) as response:
                data = response.read(2**20 + 1)
            if len(data) > 2**20:
                raise ValueError("Single source exceeds1MiB")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        digest = sha(data)
        if path in EXPECTED and digest != EXPECTED[path]:
            raise ValueError("Previously retained upstream pin differs: " + path)
        total += len(data)
        if total > 8 * 2**20:
            raise ValueError("Pinned source closure exceeds8MiB")
        dependencies = source_dependencies(data.decode(), path)
        records[path] = {"sha256": digest, "bytes": len(data), "dependencies": sorted(dependencies)}
        pending.update(dependencies - records.keys())
    result = {"schema": "e2b_sm120_tile32_private_source_acquisition_v1", "status": "PINNED_CUTE_SOURCE_CLOSURE_RETAINED_NOT_IMPORTED",
              "upstream_commit": COMMIT, "private_directory": str(directory), "sources": records,
              "source_files": len(records), "source_bytes": total, "wall_seconds": time.monotonic() - start,
              "framework_imports": 0, "GPU_calls": 0, "compilations": 0, "tensor_reads": 0,
              "root_namespace_initializer": {"path": str(directory / "flash_attn/__init__.py"),
                                             "sha256": sha((directory / "flash_attn/__init__.py").read_bytes())},
              "runtime_dependency_compatibility": None, "dispatch_allowed": False}
    output = HERE / (PREFIX + "source-acquisition-v1.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "files": len(records), "bytes": total, "receipt": str(output)}))


if __name__ == "__main__":
    main()
