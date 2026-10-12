"""Focused source/RAM controls; no physical cycle or saved-reference reconstruction."""
import ast
import builtins
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
P = 'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def rejected(call, text=None):
    try:
        call()
    except (ValueError, KeyError, SystemExit) as error:
        if text is not None:
            assert text in str(error), str(error)
        return
    raise AssertionError('Invalid metadata admitted')


def fixture(helper, prep):
    original = helper.original_packet()
    packet = copy.deepcopy(original)
    packet.update(cycle_id='CURRENT_SOURCE_ONLY_RAM_K6', source_preparation={
        'path': str(helper.PREPARATION), 'bytes': 1000, 'sha256': 'a'*64})
    packet['checkpoint_identity']['stat'][0] = 66307
    packet['source_sha256'] = {**prep['source_sha256'], str(helper.PREPARATION): 'a'*64}
    boot = 'RAM_CURRENT_BOOT'
    owner = dict(pid=5383, start_ticks=100, UID=1000, boot_id=boot, argv_sha256='b'*64,
                 cwd='/', exe='/usr/bin/Xorg', kind='graphics_only',
                 allowed_training_graphics_gpus=[0], compute_uuids=[])
    packet['graphics_session'] = [owner]
    ref = {'path': str(HERE/'RAM_ONLY_ROOT_METADATA.json'), 'bytes': 100, 'sha256': 'c'*64}
    authority = dict(schema='e2b_original_K6_current_boot_full_cycle_authority_v1', passed=True,
        source_review_passed=True, root_authorized_once=True, current_boot_id=boot,
        issued_wall_time_ns=100*10**9, valid_until_wall_time_ns=1360*10**9,
        original_packet={'path': str(helper.ORIGINAL), 'bytes': 68684, 'sha256': helper.ORIGINAL_SHA},
        source_preparation=packet['source_preparation'], source_sha256=packet['source_sha256'],
        allowed_external_owners=packet['graphics_session'],
        **{name: ref for name in ('independent_source_review', 'root_reference_read_cost',
            'current_content_join', 'current_owner_review', 'current_density_reuse_review', 'current_interpreter_review')})
    cp = packet['checkpoint_identity']
    content = dict(schema='e2b_original_K6_current_content_root_join_v1', passed=True, current_boot_id=boot,
        model=dict(path=cp['path'], stat=cp['stat'], header_sha256=cp['header_sha256'], full_sha256=original['full_checkpoint_sha256']),
        adapter=dict(path=original['initial_adapter']['path'], stat=[66307, 12, 1000, 22], full_sha256=original['identity']['adapter_sha256']),
        immutable_full_hash_receipts=[ref])
    return original, packet, authority, content, owner, boot


def authority_controls(helper, prep):
    original, packet, authority, content, owner, boot = fixture(helper, prep)
    gate = lambda p=packet, a=authority, c=content, b=boot, now=110*10**9, initial=True: helper.authority_gate(
        p, a, c, prep, original, boot=b, now_ns=now, initial=initial)
    assert gate() == content
    assert gate(now=1200*10**9, initial=False) == content
    constructed = helper.construct({'path':str(HERE/'RAM_AUTHORITY.json'),'bytes':100,'sha256':'d'*64},
        authority, content, packet['source_preparation'], prep, packet['cycle_id'], boot=boot, now_ns=110*10**9)
    assert helper.protected(constructed) == helper.protected(original)
    assert constructed['actor'] == original['actor'] and constructed['checkpoint_identity'] == packet['checkpoint_identity']
    negatives = 0
    for key in ('seeds', 'task_id', 'rollout_budget', 'learner_sequence_max', 'initial_adapter',
                'actor', 'actor_overrides', 'optimization_protocol', 'numerical_qualification', 'committed_sampler_policy'):
        bad = copy.deepcopy(packet)
        bad[key] = None
        rejected(lambda: gate(p=bad)); negatives += 1
    for key in ('passed', 'source_review_passed', 'root_authorized_once'):
        bad = copy.deepcopy(authority); bad[key] = False
        rejected(lambda: gate(a=bad)); negatives += 1
    for key in ('current_content_join', 'current_owner_review', 'current_density_reuse_review',
                'current_interpreter_review', 'root_reference_read_cost', 'independent_source_review'):
        bad = copy.deepcopy(authority); del bad[key]
        rejected(lambda: gate(a=bad)); negatives += 1
    rejected(lambda: gate(now=161*10**9)); negatives += 1
    rejected(lambda: gate(now=1361*10**9, initial=False)); negatives += 1
    rejected(lambda: gate(b='WRONG_BOOT')); negatives += 1
    for index in (1, 2, 3):
        bad = copy.deepcopy(packet); bad['checkpoint_identity']['stat'][index] += 1
        rejected(lambda: gate(p=bad)); negatives += 1
    for key in ('full_sha256', 'header_sha256', 'path'):
        bad = copy.deepcopy(content); bad['model'][key] = 'wrong'
        rejected(lambda: gate(c=bad)); negatives += 1
    bad = copy.deepcopy(packet); bad['source_sha256'] = dict(packet['source_sha256']); bad['source_sha256'].pop(next(iter(bad['source_sha256'])))
    rejected(lambda: gate(p=bad)); negatives += 1
    bad = copy.deepcopy(authority); bad['allowed_external_owners'] = []
    rejected(lambda: gate(a=bad)); negatives += 1
    assert helper.owner_set([], boot) == []
    bad = copy.deepcopy(owner); bad['compute_uuids'] = ['FOREIGN_UUID']
    rejected(lambda: helper.owner_set([bad], boot)); negatives += 1
    rejected(lambda: helper.owner_set([owner, owner], boot)); negatives += 1
    return negatives


def owner_controls(helper, prep):
    _, _, _, _, allowed, _ = fixture(helper, prep)
    rows = [[{'pid': 5383, 'type': 'G'}], [], []]
    records = []
    class Output:
        def __truediv__(self, name):
            return self
        def open(self, mode):
            assert mode == 'a'
            return io.StringIO()
    snapshot = lambda: {'gpus': [{'owners': value} for value in rows]}
    identity = lambda pid: {key: allowed[key] for key in helper.PROCESS_KEYS}
    compute = lambda: {'rows': []}
    old_verified = helper.function(helper.source('e2b_owner_snapshot_v2.py'), 'verified_graphics',
        dict(require=helper.require, EXCLUDED_UUID='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c', UUIDS=['GPU0','GPU1','GPU2']), 'original_graphics_predicate')
    namespace = dict(require=helper.require, LAB='RAM_ONLY_LAB', sample=lambda lab: snapshot(),
        tree=lambda parent: {}, process_identity=identity, compute_snapshot=compute,
        _external_for=helper.external_for,
        _verified_external=lambda *args: helper.verified_external(*args, old_verified),
        time=time, json=json, write=lambda path, value: records.append(value))
    check = helper.function(helper.owner_source(), 'check_owners', namespace, 'exact_original_owner_checker_with_owner_set')
    baseline = snapshot()
    assert check(1, (0,2), baseline, Output(), graphics_exception=[allowed])[0] == snapshot()
    negatives = 0
    rejected(lambda: check(1, (0,2), baseline, Output(), graphics_exception=[])); negatives += 1
    changed = {**allowed, 'start_ticks': allowed['start_ticks']+1}
    rejected(lambda: check(1, (0,2), baseline, Output(), graphics_exception=[changed])); negatives += 1
    rejected(lambda: check(1, (0,2), baseline, Output(), graphics_exception=[allowed],
                         compute_reader=lambda: {'rows':[{'pid':5383,'uuid':'GPU0'}]})); negatives += 1
    rows[0][0]['type'] = 'C'
    rejected(lambda: check(1, (0,2), baseline, Output(), graphics_exception=[allowed])); negatives += 1
    rows[0][0] = {'pid': 9999, 'type':'G'}
    rejected(lambda: check(1, (0,2), baseline, Output(), graphics_exception=[allowed])); negatives += 1
    rows[0] = [{'pid': 5383, 'type':'G'}, {'pid': 5384, 'type':'G'}]
    second = {**allowed, 'pid':5384, 'start_ticks':101}
    identities = {5383:identity(5383),5384:{key:second[key] for key in helper.PROCESS_KEYS}}
    called = []
    assert check(1, (0,2), baseline, Output(), graphics_exception=[allowed,second],
        identity_reader=lambda pid:(called.append(pid) or identities[pid]))[0] == snapshot()
    assert called == [5383,5384]  # Never reuse first PID identity for a second owner.
    return negatives


def source_and_namespace_controls(helper):
    original_preflight = helper.source('e2b_offpolicy_admission_v1.py')
    rendered = helper.preflight_source()
    tree = ast.parse(rendered)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'preflight')
    assert ast.unparse(node.body[1]) == '_current_gate(packet)'
    calls = []
    def stop(packet):
        calls.append('current_before_original_leaves')
        raise ValueError('RAM preflight sentinel')
    preflight = helper.function(rendered, 'preflight', {'_current_gate': stop}, 'actual_preflight_source')
    rejected(lambda:preflight({},{}), 'RAM preflight sentinel')
    assert calls == ['current_before_original_leaves']
    for name in ('checkpoint_path.open', 'numerical(packet)', 'sha(packet[\'initial_adapter\'][\'path\'])'):
        assert name in rendered and name in original_preflight
    owner = SimpleNamespace(packet_gate=None)
    evidence = SimpleNamespace(check_owners=None, verified_graphics=lambda *args:False,
        require=helper.require, LAB='RAM', sample=lambda lab:None, tree=lambda p:None,
        process_identity=lambda p:None, compute_snapshot=lambda:None, time=time,json=json,write=lambda *a:None)
    ns = dict(owner=owner, owner_evidence=evidence)
    exec('def main(): return None', ns)
    runtime = SimpleNamespace(main=ns['main'])
    original_import = builtins.__import__
    def imports(name, *args, **kwargs):
        if name == 'e2b_offpolicy_parent_eight_request_resume_20261008':
            return SimpleNamespace(prepared=lambda: runtime)
        return original_import(name,*args,**kwargs)
    old_install = helper.install
    try:
        helper.install = lambda packet: calls.append('install_current_before_parent_prepare')
        builtins.__import__ = imports
        assert helper.prepared({}) is runtime
    finally:
        builtins.__import__ = original_import
        helper.install = old_install
    assert ns['__file__'] == helper.__file__ and ns['LEARNER'] == helper.LEARNER
    assert ns['owner'] is not owner and ns['owner_evidence'] is not evidence
    assert ns['owner'].packet_gate.__code__.co_filename.endswith(':current-checkpoint')
    assert ns['owner_evidence'].check_owners.__code__.co_filename.endswith(':current-owner-set')
    # This exercises owned placement only; original multi-layer parent preparation is a held leaf.
    return dict(preflight_source_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
        packet_gate_source_sha256=hashlib.sha256(helper.packet_gate_source().encode()).hexdigest(),
        owner_source_sha256=hashlib.sha256(helper.owner_source().encode()).hexdigest())


def check():
    helper = load(HERE/(P+'helper-v1.py'), '_current_K6_helper')
    prep = load(HERE/(P+'prepare-v1.py'), '_current_K6_prepare').build()
    negative_count = authority_controls(helper, prep) + owner_controls(helper, prep)
    rendered = source_and_namespace_controls(helper)
    for name in ('helper-v1.py','learner-v1.py'):
        old_argv = sys.argv
        try:
            sys.argv = [str(HERE/(P+name))]
            code = (HERE/(P+name)).read_text()
            rejected(lambda:exec(compile(code,str(HERE/(P+name)),'exec'),
                {'__name__':'__main__','__file__':str(HERE/(P+name))}), 'Default off')
        finally:
            sys.argv = old_argv
    assert 'torch' not in sys.modules
    return {'schema':'e2b_original_K6_current_boot_source_proof_v1', 'passed':True,
        'source_review_passed':False, 'gates':7, 'negative_controls':negative_count,
        'rendered_sources':rendered, 'source_count':prep['source_count'],
        'scope':'Actual source render/inverses, actual new authority/checker/preflight first gate and owned namespace wiring; frozen physical parent/collector/learner and saved-reference leaves not executed.',
        'strict_RAM_collaborators':['root authority/content/preparation records','owner sampler/ancestry/identity/compute/log sink','original parent prepare leaf for namespace placement only'],
        'actual_framework_GPU_HTTP_Docker_queue_service_lease_model_header_payload_archive_actions':0,
        'remaining_gates':prep['remaining_gates'], 'dispatch_allowed':False,
        'complete_cycle_qualified':False,'genuine_learner_update_earned':False,'quality_qualified':False}


if __name__ == '__main__':
    began = time.monotonic()
    result = check()
    result.update(CPU_seconds=time.monotonic()-began, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (HERE/(P+'proof-v1.json')).open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(result, sort_keys=True))
