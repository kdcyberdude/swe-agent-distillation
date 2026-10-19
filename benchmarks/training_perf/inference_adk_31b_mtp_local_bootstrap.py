"""Bounded initialization proof with local draft config and unchanged gates."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp_bootstrap as base

EXTENSION='inference_31b_mtp_local_worker.LocalMtpWorkerExtension'
NATIVE_VALIDATE=base.validate_runtime


def validate_runtime(rows,*,after):
    NATIVE_VALIDATE(rows,after=after)
    for row in rows:
        if not row['local_draft_config_hook_installed']:raise ValueError('Private local draft config hook is absent')
        if row['rank']==5 and row['local_draft_config']!=dict(target_PP=6,draft_PP=1,draft_TP=1,draft_DP=1,
                actual_global_PP=6,actual_last_PP=True,forced_attention_backend='TRITON_ATTN',native_validation_not_bypassed=True):
            raise ValueError('Local assistant config or actual target pipeline topology differs')
        if row['rank']!=5 and row['local_draft_config'] is not None:raise ValueError('Non-last stage constructed a drafter')


def run(args,spec):
    old=base.EXTENSION,base.validate_runtime
    base.EXTENSION,base.validate_runtime=EXTENSION,validate_runtime
    try:return base.run(args,spec)
    finally:base.EXTENSION,base.validate_runtime=old


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
