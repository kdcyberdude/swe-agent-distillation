"""Check native-one entry and actual fresh RPC dispatch without model/GPU work."""
import ast
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import inference_adk_qat_fork_run as fork
import inference_adk_qat_mtp1_rpc_adk as entry

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017'


def spec():
    value=json.loads((BASE/'preparation/native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache/run_spec.json').read_text())
    prototype=BASE/'preparation/native_RPC_client_v684/closed_CPU_v700.json'
    scale=BASE/'runs_native_RPC_scale768_CPU_v704/worker/completion.json'
    integration=BASE/'preparation/native_RPC_integration_v718/closed_CPU_v728.json'
    value['native_rpc_transport']=dict(prototype_report=str(prototype),
        prototype_report_sha256=entry.sha(prototype),scale_report=str(scale),
        scale_report_sha256=entry.sha(scale),fork_source_sha256=entry.sha(fork.__file__))
    value['native_rpc_integration']=dict(report=str(integration),report_sha256=entry.sha(integration),
        wrapper_sha256=entry.sha(entry.rpc.__file__),native_entry_sha256=entry.sha(entry.native.__file__))
    return value


def args(tmp_path,value):
    path=tmp_path/'spec.json';path.write_text(json.dumps(value))
    return SimpleNamespace(spec=path,output=tmp_path/'worker')


def test_actual_fresh_dispatch_preserves_entire_command_tail_and_deadline(tmp_path):
    value=spec();options=args(tmp_path,value);original=runpy.run_module;observed=[]
    binary=str(entry.rpc.validate(value))
    def campaign(received):
        closure=fork.inspect.getclosurevars(fork.qat.observe_campaign)
        namespace=closure.globals['with_fork_parent'].__globals__
        task=dict(instance_id='fastapi_5077',episode_key='fastapi_5077--test')
        with patch.object(fork.time,'monotonic',return_value=100.25):
            old=fork.episode_command(Path('/unchanged/helper'),tmp_path,task,2)
            actual=namespace['episode_command'](Path('/unchanged/helper'),tmp_path,task,2)
        assert actual==[binary,*old[2:]] and actual[-1]=='102.25'
        observed.append(actual)
        assert received.output==options.output and not options.output.exists()
    def native_entry():
        with patch.object(fork.qat,'run',side_effect=campaign),patch.object(fork.qat,'observe_campaign'):
            return runpy.run_module('inference_adk_qat_fork_run',run_name='__main__')
    with patch.object(fork.sys,'argv',['one','--spec',str(options.spec),'--output',str(options.output)]), \
         patch.object(entry.native,'entry',side_effect=native_entry) as delegated:
        result=entry.run(options)
    delegated.assert_called_once_with()
    assert observed and result['__name__']=='__main__' and runpy.run_module is original
    binding=json.loads((tmp_path/'native_rpc_binding.json').read_text())
    actual=json.loads((tmp_path/'native_rpc_dispatch.json').read_text())
    assert binding['native_depth']==1 and binding['original_descriptor_and_model_entry_reused']
    assert not binding['model_policy_changed'] and binding['quality_transfer_not_evaluated']
    assert actual['actual_qualified_runpy_dispatch'] and actual['binary']==binary


def test_original_shared_git_call_still_selects_native_one():
    value=spec();tree,_=entry.native.native_entry_tree(value['shared_git_entry_source_sha256'])
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='main')
    seen=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(call)],type_ignores=[])),
        '<actual-native-one-binding>','exec'),dict(main=lambda **kwargs:seen.append(kwargs)))
    assert seen==[dict(draft_tokens=1)]
    assert any(isinstance(n,ast.ImportFrom) and n.module=='inference_adk_qat_mtp1_adk' for n in ast.walk(tree))


@pytest.mark.parametrize('field',['report_sha256','wrapper_sha256','native_entry_sha256'])
def test_stale_integration_rejected_before_native_entry(tmp_path,field):
    value=spec();value['native_rpc_integration'][field]='0'*64
    with patch.object(entry.native,'entry') as called,pytest.raises(ValueError):entry.run(args(tmp_path,value))
    called.assert_not_called();assert not (tmp_path/'native_rpc_binding.json').exists()


def test_wrong_native_one_witness_rejected_before_dispatch(tmp_path):
    value=spec();value['joint_MTP1_M32_witness_sha256']='0'*64
    with patch.object(entry.native,'entry') as called,pytest.raises(ValueError):entry.run(args(tmp_path,value))
    called.assert_not_called();assert not (tmp_path/'native_rpc_binding.json').exists()


def test_exception_restores_global_dispatch_without_model_work(tmp_path):
    options=args(tmp_path,spec());original=runpy.run_module
    with patch.object(entry.native,'entry',side_effect=RuntimeError('retained child failure')):
        with pytest.raises(RuntimeError,match='retained child failure'):entry.run(options)
    assert runpy.run_module is original and (tmp_path/'native_rpc_binding.json').is_file()
    assert not (tmp_path/'native_rpc_dispatch.json').exists()


def test_existing_binding_bytes_are_preserved(tmp_path):
    options=args(tmp_path,spec());original=runpy.run_module;path=tmp_path/'native_rpc_binding.json'
    path.write_text('preserve original bytes')
    with patch.object(entry.native,'entry') as called,pytest.raises(FileExistsError):entry.run(options)
    called.assert_not_called();assert path.read_text()=='preserve original bytes' and runpy.run_module is original
