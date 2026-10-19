"""CPU-only time/energy join at the actually scored, matched two-update point.

Include model initialization and reset warmup. Exclude export and held-out
scoring identically in both endpoints; this is not longer convergence evidence.
"""
import hashlib,json,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import large_sft_readout as energy
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:return dict(path=str(p),sha256=hashlib.file_digest(file,'sha256').hexdigest())
pair_path=A/'GPU24_quality_readout_v1.json';native_path=A/'native_quality_seed7_readout_v1.json';pilot_path=A/'GPU24_VJP_model_readout_v1.json'
pair=read(pair_path);native=read(native_path);pilot=read(pilot_path)
assert pair['passed'] and pair['short_heldout_endpoint_passed'] and pair['matched_seed_and_two_update_identity_verified']
assert native['passed'] and native['seed']==7 and native['updates']==pilot['updates']==2 and pilot['passed']
D=Path(pair['candidate_training_job']);job=read(D/'job.json');receipt=read(D/'receipt.json');output=D/'worker'
assert receipt['exit_code']==0 and not receipt['timed_out'] and receipt['reason']=='completed'
path=job['command'][job['command'].index('--plan')+1];plan=read(D/'sources'/job['source_sha256'][path])
rows=[];evidence=[ref(pair_path),ref(native_path),ref(pilot_path),ref(D/'job.json'),ref(D/'receipt.json'),ref(output/'launch.json')]
for rank in range(6):
    p=output/f'rank{rank}.result.json';result=read(p);evidence.append(ref(p))
    assert result['rank']==rank and result['complete'] and result['cleanup_complete'] and result['optimizer_steps']==2
    assert [row['repetition'] for row in result['rows']]==[0,1,2] and [row['warmup'] for row in result['rows']]==[True,False,False]
    rows.append(result['rows'])
trace=output/'energy.jsonl';assert trace.stat().st_size<=64*2**20;evidence.append(ref(trace))
with trace.open() as file:samples=energy.energy_samples((json.loads(line) for line in file if line.strip()),plan['GPU_UUIDs'])
actual=energy.endpoint_intervals(rows,read(output/'launch.json'),samples)
assert abs(actual['continuous_measured_trajectory']['seconds']-pilot['measured_loop_seconds'])<1e-6
comparison={}
for key,candidate in actual.items():
    control=native['endpoints'][key];a,b=control['energy'],candidate['energy']
    assert control['measured_updates']==candidate['measured_updates']==2 and a['boundary_brackets_complete'] and b['boundary_brackets_complete']
    assert control['scope']==candidate['scope'] and {row['uuid'] for row in a['per_GPU']}=={row['uuid'] for row in b['per_GPU']}==set(plan['GPU_UUIDs'])
    comparison[key]=dict(native_seconds=control['seconds'],candidate_seconds=candidate['seconds'],wall_speedup=control['seconds']/candidate['seconds'],
        native_joules=[a['joules_lower'],a['joules_upper']],candidate_joules=[b['joules_lower'],b['joules_upper']],
        board_energy_saving_fraction_lower=1-b['joules_upper']/a['joules_lower'],board_energy_saving_fraction_upper=1-b['joules_lower']/a['joules_upper'],
        endpoint_scope=candidate['scope'])
report=dict(schema='large_sft_short_matched_quality_time_energy_v1',passed=True,seed=7,updates=2,
    native_nll=pair['native_nll'],candidate_nll=pair['candidate_nll'],paired_heldout=pair['paired_heldout'],comparison=comparison,
    candidate_endpoints=actual,native_endpoint_readout=ref(native_path),evidence=evidence,helper_source=ref(Path(energy.__file__)),source=ref(Path(__file__)),
    longer_equivalent_quality_time_and_energy_qualified=False,multiple_seeds_qualified=False,sustained600s_qualified=False,MFU_qualified=False,scope=__doc__)
path=A/'short_matched_quality_time_energy_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(receipt=ref(path),comparison=comparison)))
