"""Validate the actual vLLM CLI graph config without model/GPU initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def worker(output):
    import torch
    import vllm.platforms as platforms
    from vllm.platforms.cpu import CpuPlatform
    # CLI default factories need a device even though no engine is created.
    # This check covers parsing only; actual GPU graph capture is separate.
    platforms.current_platform=CpuPlatform()
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    config=json.loads(Path('/config/compilation_config.json').read_text())
    control=json.loads(Path('/config/control_capture_sizes.json').read_text())
    assert config['max_cudagraph_capture_size']==640
    assert sorted(config['cudagraph_capture_sizes'])==sorted(set(control+[520,560,600,640]))
    parser=EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed=parser.parse_args(['--model','/model','--max-model-len','32768',
        '--max-num-seqs','128','--max-num-batched-tokens','8192',
        '--compilation-config',json.dumps(config),'--speculative-config',
        json.dumps(dict(method='ngram_gpu',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5))])
    args=EngineArgs.from_cli_args(parsed)
    compilation=args.compilation_config
    assert compilation.max_cudagraph_capture_size==640
    assert sorted(compilation.cudagraph_capture_sizes)==sorted(config['cudagraph_capture_sizes'])
    assert args.max_model_len==32768 and args.max_num_seqs==128 and args.max_num_batched_tokens==8192
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,native_CLI_parsed=True,GPU_initialized=False,parser_platform='explicit native CPU',
        preserved_control_sizes=len(control),additional_sizes=[520,560,600,640],compilation_config=config,
        native_source_sha256={name:hashlib.sha256(Path('/usr/local/lib/python3.12/dist-packages/vllm/config',name).read_bytes()).hexdigest() for name in ['compilation.py','vllm.py']},
        scope='CLI/schema-only CPU check. No model load, actual CUDAgraph capture/dispatch, output quality or performance qualification.')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')


def main(preparation,output):
    source=Path(__file__).resolve().parent;output.mkdir(exist_ok=False)
    (output/'cache').mkdir()
    command=['docker','run','--rm','--name','gemma-qat-graph640-CPU-v148','--network','none',
        '--cpus','1','--cpuset-cpus','30','--memory','4g','--memory-swap','4g','--pids-limit','128',
        '--mount',f'type=bind,src={source},dst=/code,readonly','--mount',f'type=bind,src={output},dst=/out',
        '--mount',f'type=bind,src={preparation},dst=/config,readonly',
        '--mount','type=bind,src=/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-qat-w4a16-ct,dst=/model,readonly',
        '--mount',f'type=bind,src={output}/cache,dst=/cache','--env','XDG_CACHE_HOME=/cache',
        '--env','PYTHONDONTWRITEBYTECODE=1','--env','OMP_NUM_THREADS=1','--env','HF_HUB_OFFLINE=1',
        '--env','TRANSFORMERS_OFFLINE=1','--entrypoint','/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
        '/code/inference_adk_qat_graph_check.py','--worker','--output','/out']
    (output/'launch.json').write_text(json.dumps(dict(command=command),indent=2)+'\n')
    try:
        with (output/'native.log').open('x') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=110,check=True)
        assert json.loads((output/'completion.json').read_text())['passed']
    finally:subprocess.run(['docker','rm','-f','gemma-qat-graph640-CPU-v148'],capture_output=True,timeout=20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true');parser.add_argument('--preparation',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.output)
    else:main(args.preparation,args.output)
