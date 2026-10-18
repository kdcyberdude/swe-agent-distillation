"""Check native optional Marlin atomic reduction against original FP64 inputs."""
import argparse
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity

MARLIN_UTILS_SHA='c51456a32fd1455e10a4b7bb83cdaae535a466720d4517230a54c2659ecb8636'


def represented_rows(inputs, reference, indices, count):
    """A256-row shape control duplicates real128 rows; it is not new useful work."""
    if count == 256:
        import torch
        return inputs[:128].repeat(2,1),reference.repeat(2,1),torch.cat([indices,indices+128])
    if count not in (128,8192):raise ValueError('Require the declared operation shapes')
    return inputs[:count],reference,indices


def worker(capture, reference, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from vllm import envs
    from vllm.model_executor.layers.quantization.utils import marlin_utils
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import should_use_atomic_add_reduce
    from inference_adk_qat_capture import CHECKPOINT_SHA256,CONFIG_SHA256
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_projection_probe import (configure_precision,original_weights,prepared_kernel,
        replica_world,scored_error)
    from inference_adk_qat_projection_reference import fingerprint
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    if sha(marlin_utils.__file__)!=MARLIN_UTILS_SHA:raise ValueError('Native Marlin dispatch source changed')
    if (prop.major,prop.minor)!=(12,0):raise ValueError('Native BF16 atomic path is disabled on SM89; test only SM120')
    model=Path('/model');manifest=json.loads((reference/'manifest.json').read_text())
    original=json.loads((capture/'manifest.json').read_text())
    if (not manifest['completed'] or manifest['cases']!=12 or
            sha(model/'config.json')!=CONFIG_SHA256 or sha(model/'model.safetensors')!=CHECKPOINT_SHA256 or
            sha(capture/'manifest.json')!=manifest['original_capture_manifest_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=original['tensor_file_sha256'] or
            sha(reference/'projection_FP64.safetensors')!=manifest['FP64_file_sha256']):
        raise ValueError('Original QAT checkpoint/input/reference changed')
    configure_precision();inputs=load_file(capture/'projection_inputs.safetensors')
    exact=load_file(reference/'projection_FP64.safetensors');output.mkdir(exist_ok=False)
    matrices=[m for m in manifest['matrices'] if m['name'].endswith('.down_proj')]
    if len(matrices)!=2:raise ValueError('Require original early/late MLP down projections')
    reports=[];saved={};flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    with replica_world(output.parent/'world1_init'),torch.inference_mode(), \
            safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
        for matrix in matrices:
            name=matrix['name'];packed,scales=original_weights(file,name)
            if (fingerprint(packed)!=matrix['packed_sha256'] or fingerprint(scales)!=matrix['scales_sha256']
                    or fingerprint(inputs[name])!=matrix['input_sha256']):
                raise ValueError('Original represented matrix/input changed')
            kernel,layer=prepared_kernel(MarlinLinearKernel,packed,scales)
            for count in (128,256,8192):
                original_count=128 if count==256 else count;key=name+f'.M{original_count}'
                values,fp64,rows=represented_rows(inputs[name],exact[key+'.FP64'],exact[key+'.rows'],count)
                x=values.cuda()
                def make(enabled):
                    def call():
                        os.environ['VLLM_MARLIN_USE_ATOMIC_ADD']=str(int(enabled))
                        if bool(envs.VLLM_MARLIN_USE_ATOMIC_ADD)!=enabled:raise ValueError('Native environment cache changed dispatch')
                        if should_use_atomic_add_reduce(len(x),1536,x.shape[1],x.device,x.dtype)!=enabled:
                            raise ValueError('Native atomic dispatch differs from expected original geometry')
                        return kernel.apply_weights(layer,x)
                    return call
                eager=dict(native=make(False),atomic=make(True))
                modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
                errors={};measured={};passed=True
                for mode,calls in modes.items():
                    errors[mode]=[]
                    # Independent replays catch nondeterministic atomic outliers
                    # and stale output accumulation on repeated graph launches.
                    for repeat in range(3):
                        samples={backend:call()[rows.cuda()].cpu() for backend,call in calls.items()}
                        score={backend:scored_error(fp64,value,rows) for backend,value in samples.items()}
                        score['candidate_to_native']=error_metrics(samples['native'].double(),samples['atomic'])
                        passed &= all(score[backend]['passed'] for backend in calls)
                        passed &= score['candidate_to_native']['normalized_RMS_error']<=.015625
                        errors[mode].append(score)
                        saved.update({name+f'.M{count}.'+mode+'.'+backend+f'.r{repeat}':v for backend,v in samples.items()})
                    measured[mode]=timings(calls,flush)
                row=dict(name=name,rows=count,duplicated_original128_shape_control=count==256,
                    passed=bool(passed),errors=errors,timings=measured,
                    medians={mode:{backend:{state:statistics.median(r['GPU_ms'] for r in values)
                    for state,values in states.items()} for backend,states in backends.items()}
                    for mode,backends in measured.items()})
                reports.append(row)
                with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                if not passed:break
                del modes,eager,x,values
            if not passed:break
    save_file(saved,output/'sampled_outputs.safetensors')
    result=dict(passed=len(reports)==6 and all(r['passed'] for r in reports),cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        original_FP64_manifest_sha256=sha(reference/'manifest.json'),
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Only native optional atomic reduction of original QAT/BF16 early/late MLP down projections. '
        'SM89 native BF16 path rejects atomics, so no redundant4090 GPU run. '
        'Original represented FP64 and unchanged BF16 computation budget; three independent samples per eager/graph mode. '
        'M256 repeats original128 inputs solely for shape coverage; no32K or useful-work claim. '
        '10 alternating warm/evicted timings; native4-bit weights and BF16 activations unchanged. '
        'No assertion of identical accumulation precision/order, full-model accuracy, throughput or MFU.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError('Original FP64/BF16 computation gate failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)
