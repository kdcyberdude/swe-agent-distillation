"""Bounded common-input native TP1/native TP2/full-input TP2 QAT diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

from inference_bench import ROOT,sha,write
from inference_mirage_screen import baseline_ready
from inference_qat_full_input import FullInputParallelLinear
import inference_qat_probe as original


KEYS=[str(i) for i in original.LAYERS]+[f'{i}-o' for i in original.LAYERS]


def configuration(model,parallel,lora):
    cfg=model.hf_text_config
    quant=model.hf_config.quantization_config
    weight=quant['config_groups']['group_0']['weights']
    if (lora is not None or model.dtype!=torch.bfloat16 or model.quantization!='compressed-tensors' or
            (cfg.hidden_size,cfg.num_hidden_layers,cfg.intermediate_size)!=(5376,60,21504) or
            (parallel.tensor_parallel_size,parallel.pipeline_parallel_size) not in ((1,6),(2,3)) or
            parallel.data_parallel_size!=1 or quant['format']!='pack-quantized' or
            (weight['group_size'],weight['num_bits'],weight['symmetric'])!=(32,4,True)):
        raise ValueError('Keep original Gemma31B BF16/group32 symmetric int4 and TP1PP6/TP2PP3')


class NativeProbeWorker(original.QATProbeWorker):
    def load_model(self,*,load_dummy_weights=False):
        configuration(self.model_config,self.parallel_config,self.lora_config)
        super().load_model(load_dummy_weights=load_dummy_weights)
        for name,layer in self.get_model().named_modules():
            for index in original.LAYERS:
                if name.endswith(f'.layers.{index}.self_attn.o_proj'):
                    key=f'{index}-o';self.probe_layers[key]=layer
                    def capture(module,inputs,output,key=key):
                        if self.capture_active and inputs[0].shape[0]==1:
                            y=output[0] if isinstance(output,tuple) else output
                            self.captured[key]=dict(x=inputs[0].detach().clone(),native=y.detach().clone())
                    layer.register_forward_hook(capture)

    @torch.inference_mode()
    def operation_timings(self,directory,output):
        from vllm.distributed import get_tp_group
        group=get_tp_group();device=torch.cuda.current_device();flush=torch.empty(256*1024*1024,dtype=torch.uint8,device=device)
        reports=[]
        for key,layer in self.probe_layers.items():
            x=torch.load(Path(directory)/f'layer{key}.pt',weights_only=True)['x']
            local=x.chunk(group.world_size,dim=-1)[group.rank_in_group].contiguous().cuda()
            layer(local);torch.cuda.synchronize()
            samples={name:[] for name in ('warm','cold')}
            for name in samples:
                for repeat in range(10):
                    if name=='cold':flush.fill_(repeat)
                    torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
                    began=time.monotonic_ns();start.record();layer(local);stop.record();torch.cuda.synchronize()
                    samples[name].append(dict(GPU_ms=start.elapsed_time(stop),wall_ms=(time.monotonic_ns()-began)/1e6))
            reports.append(dict(key=str(key),input_shape=list(local.shape),full_input_size=layer.input_size,
                layer_class=type(layer).__name__,quant_method=type(layer.quant_method).__name__,samples=samples))
        prop=torch.cuda.get_device_properties(device)
        row=dict(rank=self.parallel_config.rank,TP_rank=group.rank_in_group,uuid=str(prop.uuid),arch=prop.major*10+prop.minor,
            operations=reports,cache_flush_bytes=flush.numel(),scope='Untimed warmup;10warm/10cold standalone calls on actual native captured BF16 inputs. CUDA event and host wall include native collectives. These are isolated operation timings, not full-model speed or quality.')
        write(Path(output)/f'operation-timings-rank{self.parallel_config.rank}.json',row)
        return row


class FullInputProbeWorker(NativeProbeWorker):
    def load_model(self,*,load_dummy_weights=False):
        from vllm.model_executor.models import gemma4
        from vllm.model_executor.layers.linear import RowParallelLinear
        if self.parallel_config.tensor_parallel_size!=2 or gemma4.RowParallelLinear is not RowParallelLinear:
            raise ValueError('Only untouched native Gemma4 TP2 construction is eligible')
        gemma4.RowParallelLinear=FullInputParallelLinear
        try:super().load_model(load_dummy_weights=load_dummy_weights)
        finally:gemma4.RowParallelLinear=RowParallelLinear
        layers={name:layer for name,layer in self.get_model().named_modules() if isinstance(layer,FullInputParallelLinear)}
        if len(layers)!=40:raise ValueError('Require both original projections in every one of20 local layers')


def attention_reference(common,output,model):
    from safetensors import safe_open
    from mirage_projection import errors
    rows=[]
    with safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
        for index in original.LAYERS:
            key=f'{index}-o';x=torch.load(common/f'layer{key}.pt',weights_only=True)
            prefix=f'model.language_model.layers.{index}.self_attn.o_proj.'
            packed,scales=[file.get_tensor(prefix+k) for k in ('weight_packed','weight_scale')]
            exact,rounded=original.references(x['x'],packed,scales)
            outputs=[torch.load(p,weights_only=True)['output'] for p in sorted(output.glob(f'layer{key}-rank*.pt'))]
            if len(outputs)!=2 or not torch.equal(*outputs):raise ValueError('Both peers must return identical complete output')
            tensors=dict(**x,candidate=outputs[0],reference=exact,bf16_dequant_reference=rounded)
            if any(not torch.isfinite(t).all() for t in tensors.values()) or not exact.square().sum():raise ValueError('Invalid actual attention projection data')
            torch.save(tensors,output/f'layer{key}-reference.pt')
            row=dict(layer=index,native_error=errors(x['native'],exact),candidate_error=errors(outputs[0],exact),
                bf16_output_mismatches=int((x['native']!=outputs[0]).sum()),
                packed_weight_sha256=hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
                weight_scale_sha256=hashlib.sha256(scales.view(torch.uint8).numpy().tobytes()).hexdigest())
            rows.append(row)
    write(output/'attention_results.json',rows)
    if any(r[k]['relative_l2']>.01 or r[k]['max_error_over_reference_rms']>.1 for r in rows for k in ('native_error','candidate_error')):
        raise ValueError('Original native/FP64 numerical limits failed for attention projection')


def worker(args,spec):
    import vllm
    models=[];llm=vllm.LLM
    def construct(**kwargs):
        kwargs['worker_cls']='inference_qat_full_input_probe.'+('FullInputProbeWorker' if phase=='full_input' else 'NativeProbeWorker')
        model=llm(**kwargs);models.append(model);return model
    vllm.LLM=construct
    phase=args.phase
    try:
        args.phase='capture' if phase=='capture' else 'tp2'
        original.worker(args,spec)
    finally:args.phase=phase;vllm.LLM=llm
    if len(models)!=1:raise ValueError('Require one bounded model engine per phase')
    common=args.output/'common' if phase=='capture' else args.common
    if phase!='capture':attention_reference(common,args.output,ROOT/'models'/original.MODELS[1])
    models[0].collective_rpc('operation_timings',args=(str(common),str(args.output)))
    write(args.output/'full_input_probe.json',dict(completed=True,promoted=False,phase=phase,
        original_probe_sha256=sha(Path(original.__file__)),wrapper_sha256=sha(Path(__file__)),
        projection_source_sha256=sha(Path(__file__).with_name('inference_qat_full_input.py')),
        scope='Six common real projection inputs; native TP1, native TP2 and full-input TP2 remain separate phases. Original int4/BF16 precision, natural model outputs and frozen full quality remain unchanged. This probe cannot qualify a serving configuration.'))


def run(args,spec):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=UUIDS:raise ValueError('Reserve only physical0–5')
    for name,digest in spec['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Probe source changed')
    baseline_ready(Path(spec['baseline_job']),Path(spec['baseline_audit']))
    args.output.mkdir(parents=True,exist_ok=False);ipc=Path(tempfile.mkdtemp(prefix='fullk-',dir='/alex/gemma_swe_artifacts'))
    write(args.output/'launch.json',dict(spec=spec,ipc=str(ipc),scope='Three sequential bounded native-model loads. No candidate model generations; only original two-token capture and six common-input projection calls.'))
    for phase in ('capture','native_tp2','full_input'):
        temporary=ipc/phase;temporary.mkdir();env=dict(os.environ,TMPDIR=str(temporary),VLLM_RPC_BASE_PATH=str(temporary),
            VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(Path(__file__).parent))
        for key in ('VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH'):
            env[key]=str(args.output/'cache'/phase/key)
        command=[sys.executable,str(Path(__file__).resolve()),'worker','--spec',str(args.spec),'--phase',phase,
            '--common',str(args.output/'capture/common'),'--output',str(args.output/phase)]
        with (args.output/(phase+'.log')).open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=400,check=True)
        receipt=json.loads((args.output/phase/'full_input_probe.json').read_text())
        if not receipt['completed'] or receipt['phase']!=phase:raise ValueError('Missing complete phase receipt')
        if phase=='capture' and any(not(args.output/'capture/common'/f'layer{k}.pt').exists() for k in KEYS):
            raise ValueError('Capture all three MLP and three attention native inputs first')
    write(args.output/'completion.json',dict(completed=True,promoted=False,full_quality_qualified=False,
        scope='Operation evidence only. Separate independent CPU tensor/weight/reference/timing audit required before any candidate model screen. No Mirage kernel or full persistent megakernel introduced.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('run','worker'))
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('capture','native_tp2','full_input'));parser.add_argument('--common',type=Path)
    args=parser.parse_args();spec=json.loads(args.spec.read_text());{'run':run,'worker':worker}[args.action](args,spec)
