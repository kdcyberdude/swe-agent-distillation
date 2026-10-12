"""Run the unchanged training benchmarks with process-scoped NCCL SYS routing."""
import hashlib
from pathlib import Path
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("current", "fixed"):
        raise SystemExit("Use current or fixed, followed by the original benchmark arguments")
    kind = sys.argv.pop(1)
    sources = [Path(__file__).resolve()]
    if kind == "current":
        import run_current as benchmark
        parent = Path(__file__).with_name("configured_parent.py").resolve()
        sources.append(parent)
        original_command = benchmark.command

        def command(identity, execute):
            argv = original_command(identity, execute)
            argv[1] = str(parent)
            return argv

        benchmark.command = command
    else:
        import run_training as benchmark
        original_case = benchmark.case

        def case(output, name, command, env, timeout):
            return original_case(output, name, command, {**env, "NCCL_P2P_LEVEL": "SYS"}, timeout)

        benchmark.case = case
    original_write = benchmark.write

    def write(path, value):
        if path.name in ("inputs.json", "run.json"):
            value["benchmark_configuration"] = {
                "NCCL_P2P_LEVEL": "SYS",
                "scope": "Process-scoped topology override; original numerical code and gates retained",
                "configuration_source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            }
        original_write(path, value)

    benchmark.write = write
    return benchmark.main()


if __name__ == "__main__":
    raise SystemExit(main())
