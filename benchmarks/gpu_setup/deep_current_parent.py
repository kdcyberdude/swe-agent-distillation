"""Reuse the qualified eight parent with a source-pinned profiling worker."""
from pathlib import Path
from types import CodeType, FunctionType

import eight_parent as existing


def main():
    build = existing.parent.build

    def pinned_build(args):
        manifest, ready = build(args)
        if manifest is not None:
            for path in (Path(existing.__file__), Path(__file__).with_name("deep_profile_runtime.py")):
                manifest["source_sha256"][str(path.relative_to(existing.ROOT))] = existing.parent.p.sha(path)
        return manifest, ready

    existing.parent.build = pinned_build
    constants = list(existing.main.__code__.co_consts)
    builders = [i for i, item in enumerate(constants) if isinstance(item, CodeType) and item.co_name == "benchmark_build"]
    if len(builders) != 1:
        raise RuntimeError("Expected the existing nested build seam")
    index = builders[0]
    names = list(constants[index].co_consts)
    if names.count("eight_replay_worker.py") != 1:
        raise RuntimeError("Expected the existing worker-name seam")
    names[names.index("eight_replay_worker.py")] = "deep_current_worker.py"
    constants[index] = constants[index].replace(co_consts=tuple(names))
    entry = FunctionType(existing.main.__code__.replace(co_consts=tuple(constants)),
                         {**vars(existing), "__file__": str(Path(__file__).resolve())})
    entry()


if __name__ == "__main__":
    main()
