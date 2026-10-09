"""Pinned V2 qualification functions; V3 output/admission binding only."""
import hashlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-grouped-training-binding-resume-20261009-readout-'
READER=HERE/(PREFIX+'reader-v2.py')
READER_SHA='e64236793d6f99c7ffdebab07b935b2508a76ebb088177294d5a218cdd67aa64'


def load_reader():
    if hashlib.sha256(READER.read_bytes()).hexdigest()!=READER_SHA:
        raise ValueError('Exact immutable V2 reader source required')
    spec=importlib.util.spec_from_file_location('pinned_grouped_training_readout_v2',READER)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    reader.BOUND=HERE/(PREFIX+'bound-preparation-v3.json')
    reader.AP=HERE/(PREFIX+'admitted-plan-v3.json')
    reader.RESULT=HERE/(PREFIX+'result-v3.json')
    return reader


def main():
    load_reader().main()


if __name__=='__main__':main()
