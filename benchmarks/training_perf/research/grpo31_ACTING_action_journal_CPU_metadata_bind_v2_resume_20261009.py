"""Metadata-only binder with the complete imported strict CPU reader closure."""
import argparse
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

import grpo31_ACTING_action_journal_CPU_prepare_resume_20261009 as prior


def bind(mode):
    old=prior.old; reader=prior.reader
    sources=old.read(prior.HERE/(prior.PREFIX+'CPU-reader-source-supplement-v1.json'))['source_sha256']
    supplement=prior.HERE/(prior.PREFIX+'CPU-reader-source-supplement-v1.json')
    sources={**sources,str(supplement):old.sha(supplement),str(Path(__file__).resolve()):old.sha(__file__)}
    def read(path):
        result=old.read(path)
        if Path(path)==prior.prospective(mode):
            result['source_sha256']={**result['source_sha256'],**sources}
        return result
    namespace=dict(old.__dict__,HERE=prior.HERE,ROOT=prior.ROOT,PREFIX=prior.PREFIX,
        prospective=prior.prospective,reader=SimpleNamespace(**reader.__dict__),read=read)
    function=old.bind_metadata
    FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bind-metadata',choices=prior.reader.MODES)
    args=parser.parse_args()
    if not args.bind_metadata:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded CPU45 closed metadata only')
    bind(args.bind_metadata)


if __name__=='__main__':main()
