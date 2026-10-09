"""Default-off one raw replica update1; earned native/raw strict controls reused."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-resume-20261010-"
CHILD = HERE / (PREFIX + "replica-full-update-child-v1.py")


def load_child():
    spec = importlib.util.spec_from_file_location("owned_replica_update1_child", CHILD)
    child = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(child)
    return child


def admission(path):
    return load_child().make_route().admission(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    child = load_child()
    if args.plan != child.AP or not args.output:
        raise RuntimeError("Exact root replica update1 controller AP/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Replica whole210s controller")))
    signal.alarm(210)
    try:
        child.make_route().controller_run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
