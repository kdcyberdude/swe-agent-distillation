"""Original failfast scorer with explicit all-six recovered-capture admission."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import long32k_train_K6_attention_failfast_world3_5090_replay_v2 as frozen
import long32k_train_K6_recovered_replay_binding_v1 as binding

ROOT,LAB=frozen.ROOT,frozen.LAB
IDENT='LONG32KTRAINK6RECOVEREDATTENTIONWORLD35090V1'
UNIT='grpo-lab-long32ktraink6recoveredattentionworld35090v1.service'
OUT=LAB/'experiments'/IDENT
PORT=29786
REVIEW_KIND='long32k_train_K6_recovered_postcompaction_replay_independent_CPU_source_review_v1'
MANIFEST_KIND='long32k_train_K6_recovered_attention_failfast_world3_parent_manifest_v1'
_preflight_scope={**frozen._preflight.__globals__,'IDENT':IDENT,'UNIT':UNIT,'OUT':OUT,
    'PORT':PORT,'binding':binding,'__file__':__file__}
_preflight=FunctionType(frozen._preflight.__code__.replace(co_consts=tuple(
    MANIFEST_KIND if value=='long32k_train_K6_attention_failfast_world3_parent_manifest_v2' else
    REVIEW_KIND if value=='long32k_train_K6_postcompaction_replay_independent_CPU_source_review_v2' else value
    for value in frozen._preflight.__code__.co_consts)),_preflight_scope)


def preflight(path):
    manifest,evidence,segments=_preflight(path)
    frozen.require(manifest['diagnostic_strategy']==frozen.STRATEGY
        and manifest['positive_subset_qualification_requires_every_postcompaction_action'] is True
        and manifest['negative_counterexample_may_stop_remaining_replay'] is True
        and evidence['kind']==binding.KIND and evidence['original_group_status'] in
            ('six_terminal_attempts_complete_capture','six_terminal_attempts_incomplete_capture')
        and len(evidence['original_terminal_group']['episodes'])==6,
        'Exact six original outcomes and unchanged collective failfast scope required')
    return manifest,evidence,segments


_scope={**frozen.__dict__,'preflight':preflight,'IDENT':IDENT,'UNIT':UNIT,'OUT':OUT,'PORT':PORT,
    '__file__':__file__}
run=FunctionType(frozen.run.__code__,_scope)
classify_candidate=frozen.classify_candidate
rank_decision=frozen.rank_decision
check_budget=frozen.frozen.check_budget


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path);parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if args.manifest is None:
        frozen.require(not args.preflight_only,'Explicit actual manifest required for preflight')
        print(json.dumps({'mode':'CPU_default_dry_no_actions','actual_all6_evidence_sha256':None,
            'actual_timeout_seconds':None,'optimizer_admission':False,'whole_K6_training_admission':False}))
    elif args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
