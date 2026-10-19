"""First-principles scenarios from the original header/native BF16 KV geometry."""
import json
from pathlib import Path
import struct

from prepare_partition import ROOT, HERE, sha, save
from audit_natural_pipeline import useful_work


def analyze():
    kvpath = HERE/'KV_capacity_content_accounting_v1.json'
    kv = json.loads(kvpath.read_text())
    measuredpath = HERE/'prefill_coalesced_history_closed_audit_v1.json'
    measured = json.loads(measuredpath.read_text())['measurements']['serial_before']['hardware']['per_gpu']
    model = ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    with model.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        assert size < 20*2**20
        header_bytes = stream.read(size)
    header = json.loads(header_bytes)
    peak = 1124100000000000
    context = 32768
    # Difference of the independently maintained useful-work ledger includes one
    # model decode, all ten global/fifty local attentions, and the output head.
    decode_flops = useful_work(context-2, 2)-useful_work(context-2, 1)
    ranks = []
    for rank in kv['per_rank']:
        lo, hi = rank['start_layer'], rank['end_layer']
        layers = [r for r in kv['per_layer'] if lo <= r['layer'] < hi]
        payload = sum(2*r['kv_heads']*r['head_dim']*2*(context if r['kind'] == 'full_attention' else 1024)
                      for r in layers)
        prefixes = tuple(f'model.language_model.layers.{i}.' for i in range(lo, hi))
        weights = sum(v['data_offsets'][1]-v['data_offsets'][0] for k, v in header.items()
                      if k.startswith(prefixes) and k.endswith(('.weight_packed', '.weight_scale')))
        if rank['rank'] == 5:
            v = header['lm_head.weight']
            weights += v['data_offsets'][1]-v['data_offsets'][0]
        bandwidth = measured[str(rank['rank'])]['memory_bandwidth_B_s']
        ranks.append(dict(rank=rank['rank'], nominal_bandwidth_B_s=bandwidth,
            BF16_KV_payload_read_per_independent_32K_decode_bytes=payload,
            checkpoint_projection_and_head_bytes=weights))
    scenarios = []
    for batch in (6, 24):
        for accepted in (1, 2, 5):
            rates = [accepted*r['nominal_bandwidth_B_s']/(r['checkpoint_projection_and_head_bytes']/batch+
                     r['BF16_KV_payload_read_per_independent_32K_decode_bytes']) for r in ranks]
            limiting = min(range(6), key=rates.__getitem__)
            rate = rates[limiting]
            scenarios.append(dict(independent_requests_per_model_batch=batch,
                accepted_outputs_per_KV_scan_assumption=accepted, limiting_rank=limiting,
                idealized_aggregate_output_tokens_s=rate,
                idealized_useful_decode_MFU_pct=100*rate*decode_flops/peak))
    result = dict(context_tokens=context, useful_decode_FLOPs_per_output=decode_flops,
        fixed_reference_peak_FLOPs_s=peak, output_tokens_s_for50pct_decode_MFU=.5*peak/decode_flops,
        ranks=ranks, scenarios=scenarios,
        assumptions=['Independent request KV data; one complete BF16 K/V scan per verification.',
            'Projection weights are amortized over the entire stated batch. Header bytes are an approximation of runtime projection traffic; native K/V weight aliasing and allocator layouts are not established here.',
            'Nominal DRAM bandwidth and perfect inter-stage overlap; no attention, projection, head, launch, feedback, communication or draft latency added.',
            'No cross-call cache reuse credited; cache-hit rates were not measured. This is a scenario, not a proven hardware upper bound.',
            'Multiple accepted outputs share one scan only hypothetically; full acceptance, native kernel reuse and model quality are not proved.'],
        scope='Explains why fixing local prefill contention alone may not deliver50% on long replies. '
              'Neither higher concurrency nor speculation is admitted by this calculation. No useful32K/native600s result.',
        corrects='v1 evaluated the marginal decode beyond the configured combined context; v2 uses32766prompt+2output tokens. The KV traffic scenario conservatively scans32768positions; conclusions remain scenarios, not hardware bounds.',
        source_sha256={str(p):sha(p) for p in (kvpath, measuredpath, Path(__file__).resolve())})
    save(HERE/'decode_bandwidth_scenarios_CPU_v2.json', result)
    print(json.dumps(dict(required_output_tokens_s=result['output_tokens_s_for50pct_decode_MFU'], scenarios=scenarios)))


if __name__ == '__main__': analyze()
