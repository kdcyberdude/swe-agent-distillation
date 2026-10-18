"""Prove aligned records, partial reads and asynchronous native lifetimes.

Debug hashes and exact comparisons synchronize. This is a storage/ownership
proof on represented values, not a throughput, model or quality result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_ans_field_records as fields
    from . import large_sft_ans_probe as parent
except ImportError:
    import large_sft_ans_field_records as fields
    import large_sft_ans_probe as parent


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_field_record_proof'] is True
    return plan


def digest(torch, value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def run(plan, output):
    import torch
    from safetensors import safe_open
    assert not torch.cuda.is_initialized()
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s ANS field proof')))
    signal.alarm(180)
    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    report = dict(schema='large_sft_ANS_field_record_operation_v1', complete=False, records=[], backends=[],
        debug_hashes_preclude_performance_claim=True, actual_SFT_FLOPs_credited=0,
        model_integration_admitted=False, MFU_qualified=False, training_quality_qualified=False, scope=__doc__)
    parent.write(output/'result.json', report)
    for card in plan['physical_gpus']:
        torch.cuda.set_device(card)
        device = torch.device('cuda', card)
        props = torch.cuda.get_device_properties(card)
        assert str(props.uuid).removeprefix('GPU-') == plan['GPU_UUIDs'][card].removeprefix('GPU-')
        torch.cuda.set_per_process_memory_fraction(6*2**30/props.total_memory, card)
        backend = fields.Backend(plan)
        retained = []
        try:
            words = (torch.arange(3*48384,device=device,dtype=torch.int32)%65536).to(torch.int16)
            canary = words.view(torch.bfloat16)
            packed, metadata = backend.encode(torch,canary)
            retained.append(('all_BF16_words',canary,packed,metadata))
            for index, case in enumerate(plan['cases']):
                parts = []
                for name in ('gate_up','down'):
                    reference = case[name]
                    assert parent.sha(reference['path']) == reference['sha256']
                    with safe_open(reference['path'],framework='pt',device='cpu') as file:
                        parts.append(file.get_tensor('output'))
                gate, up = parts[0].split(21504,dim=1)
                value = torch.cat([part.reshape(-1) for part in (gate,up,parts[1])]).to(device)
                packed, metadata = backend.encode(torch,value)
                retained.append((f'natural_packet{index}',value,packed,metadata))
            assert len(retained) == 4
            for label, value, packed, metadata in retained:
                before = digest(torch,packed)
                input_before = digest(torch,value)
                expected = dict(zip((name for name,_ in fields.FIELDS),
                    value.split([metadata['tokens']*width for _,width in fields.FIELDS])))
                checks = []
                for names in (['down'],['gate','up'],['up'],['gate','up','down']):
                    decoded = backend.decode(torch,packed,metadata,names)
                    assert list(decoded) == names
                    for name in names:
                        assert torch.equal(decoded[name].view(torch.int16),expected[name].view(torch.int16))
                        checks.append(dict(field=name,words=decoded[name].numel(),exact=True))
                # Invalid generations and ranges must fail before a native
                # decode is queued, while the original retained record survives.
                old_batches = backend.batches
                bad = packed.clone()
                bad_metadata = {**metadata,'packed_version':bad._version}
                bad[0].bitwise_xor_(1)
                cases = [(bad,bad_metadata,['down']),
                    (packed,metadata,['unknown']),
                    (packed,{**metadata,'bytes':metadata['bytes']+1},['down'])]
                changed = {**metadata,'fields':[dict(field) for field in metadata['fields']]}
                changed['fields'][1]['offset'] += 1
                cases.append((packed,changed,['up']))
                misaligned = torch.empty(packed.numel()+1,device=device,dtype=torch.uint8)[1:]
                misaligned.copy_(packed)
                cases.append((misaligned,{**metadata,'packed_version':misaligned._version},['down']))
                for candidate, description, names in cases:
                    try:
                        backend.decode(torch,candidate,description,names)
                    except AssertionError:
                        pass
                    else:
                        raise AssertionError('Invalid record accepted')
                assert backend.batches == old_batches
                assert digest(torch,packed) == before and digest(torch,value) == input_before
                report['records'].append(dict(physical_gpu=card,label=label,tokens=metadata['tokens'],
                    packed_bytes=packed.numel(),packed_sha256=before,input_sha256=input_before,
                    field_reads=checks,invalid_record_controls=5,all_original_bytes_and_versions_unchanged=True))
                parent.write(output/'result.json',report)
                del decoded,expected,bad,bad_metadata,cases,changed,misaligned,candidate,description,names
            retained.clear()
            del words,canary,value,packed,metadata,parts,gate,up
        finally:
            if backend.codec is not None and not backend.closed:
                proof = backend.close()
                report['backends'].append(dict(physical_gpu=card,proof=proof))
                parent.write(output/'result.json',report)
        torch.cuda.synchronize(card)
    assert len(report['records']) == 8 and len(report['backends']) == 2
    assert all(row['proof']['all_owners_closed'] for row in report['backends'])
    report.update(complete=True,passed=True,seconds=time.monotonic()-began)
    parent.write(output/'result.json',report)
    signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = validate(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        assert parent.sha(path) == digest,path
    run(plan,args.output)


if __name__ == '__main__':
    main()
