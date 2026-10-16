"""Pure BF16/F32 SFT with operation-qualified fused MLP and score tile candidates."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('bf16_fused_runner', HERE.parent / 'small_sft_run.py')
    runner = importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    original = runner.load
    providers = {'small_sft_score_attention.py': 'small_sft_util50_score_workspace.py',
                 'small_sft_attention_cache23.py': 'small_sft50_stream_cache.py',
                 'small_sft_mlp_replay.py': 'small_sft_util50_peer_bank_binding.py'}
    def selected(path, name):
        module = original(HERE / providers[path.name], name) if path.name in providers else original(path, name)
        if path.name == 'small_sft_score_attention.py':
            create = module.create
            module.create = lambda torch, *, enabled: create(torch, enabled=enabled,
                tile=2 if torch.cuda.get_device_capability()[0] == 8 else 4)
        return module
    runner.load = selected
    import json,os,sys,torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    spec=importlib.util.spec_from_file_location('compact_mask',HERE/'small_sft_util50_compact_mask.py')
    masks=importlib.util.module_from_spec(spec);spec.loader.exec_module(masks)
    spec=importlib.util.spec_from_file_location('ple_replay',HERE/'small_sft_util50_ple_replay.py')
    ple=importlib.util.module_from_spec(spec);spec.loader.exec_module(ple)
    with masks.binding(torch,gemma) as mask_state, ple.binding(torch,gemma) as ple_state:
        runner.main()
    output=Path(sys.argv[sys.argv.index('--output')+1]);rank=int(os.environ['LOCAL_RANK'])
    (output/f'rank{rank}.mask.json').write_text(json.dumps(mask_state,indent=2)+'\n')
    (output/f'rank{rank}.ple-replay.json').write_text(json.dumps(ple_state,indent=2)+'\n')

    import json,os,sys,torch
    output=Path(sys.argv[sys.argv.index('--output')+1]);rank=int(os.environ['LOCAL_RANK'])
    stats=torch.cuda.memory_stats()
    (output/f'rank{rank}.allocator.json').write_text(json.dumps(dict(rank=rank,
      allocation_cap_GiB=30 if rank in (0,1,5) else 23,
      stats={k:stats[k]for k in ('num_alloc_retries','num_ooms','allocated_bytes.all.peak','reserved_bytes.all.peak')},
      scope='Original allocatorbudgets; singlecompactglobalVJPscratch plusleanBF16MLP.'),indent=2)+'\n')
