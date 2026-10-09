"""Unchanged grounded episode runner, privately routed to real dual BASE authority."""
from types import FunctionType


def bind_runner(original,authority):
    namespace=dict(original.__dict__,common=authority)
    for name,value in original.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is original.__dict__:
            bound=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__;namespace[name]=bound
    return namespace


def main():
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[3]
    sys.path[:0]=[str(root/'grpo_workstation_lab/adapters'),str(root/'grpo_workstation_lab/orchestration'),str(root/'benchmarks')]
    import fresh_grounded_K6_capture_runner_v1 as original
    import grpo31_genuine_authority_resume_20261008 as authority
    return bind_runner(original,authority.common_namespace())['main']()


if __name__=='__main__':main()
