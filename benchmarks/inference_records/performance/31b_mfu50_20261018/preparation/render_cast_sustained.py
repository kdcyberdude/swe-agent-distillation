"""Export closed600s measurements as CSV and a standalone scientific figure."""
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def keep(path,data):
    if path.exists():
        assert path.read_bytes()==data,'Preserve differing measurement artifacts'
    else:path.write_bytes(data)


def dram(hardware,kind):
    return sum(r['metrics'][f'DRAM {kind} Bandwidth [Throughput %]']['mean_GB_s'] for r in hardware['per_gpu'].values())


def row(minute,power,hardware,lower,upper):
    return dict(minute=minute,prefill_only_MFU_lower_pct=lower,prefill_only_MFU_upper_pct=upper,
        six_board_mean_W=power['sum_mean_board_watts'],six_board_observed_energy_J=power['observed_power_integral_joules'],
        DRAM_read_GB_s=dram(hardware,'Read'),DRAM_write_GB_s=dram(hardware,'Write'),
        NVML_PCIe_RX_reported_kB_s=sum(r['pcie']['pcie_rx_nvml_kb_s']['mean'] for r in power['per_gpu'].values()),
        NVML_PCIe_TX_reported_kB_s=sum(r['pcie']['pcie_tx_nvml_kb_s']['mean'] for r in power['per_gpu'].values()))


def render(audit,version):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads(audit.read_text())
    assert data['closed'] and data['completion_observer_qualified'] and data['all_fixed_windows_counter_power_coverage_passed']
    assert data['fixed_window']['seconds']==600 and len(data['minute_windows'])==10
    rows=[row(r['minute'],r['power_energy'],r['hardware'],r['prefill_only_MFU_lower_pct'],r['prefill_only_MFU_upper_pct']) for r in data['minute_windows']]
    aggregate=row('full600',data['fixed_window_power_energy'],data['fixed_window_hardware'],data['prefill_only_MFU_lower_pct'],data['prefill_only_MFU_upper_pct'])
    root=audit.parent.parent;stem='cast_sustained_diagnostic_'+version
    output=io.StringIO();writer=csv.DictWriter(output,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows+[aggregate])
    csv_path=root/(stem+'_minutes.csv');keep(csv_path,output.getvalue().encode())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    x=[r['minute'] for r in rows];lower=[r['prefill_only_MFU_lower_pct'] for r in rows];upper=[r['prefill_only_MFU_upper_pct'] for r in rows]
    axes[0,0].fill_between(x,lower,upper,color='#4c78a8',alpha=.2,label='Prefill completion bounds')
    axes[0,0].plot(x,lower,'o-',color='#1f5c99',label='Conservative lower bound')
    axes[0,0].axhline(50,color='#b54730',linestyle='--',label='50% target')
    axes[0,0].set_ylabel('Published BF16-reference MFU (%)');axes[0,0].legend(fontsize=8)
    axes[0,0].set_title(f"Full600 lower bound: {aggregate['prefill_only_MFU_lower_pct']:.3f}%")
    axes[0,1].plot(x,[r['six_board_mean_W'] for r in rows],'o-',color='#8b5f9e')
    axes[0,1].set_ylabel('Six-board mean power (W)')
    axes[0,1].set_title(f"Full600 observed board energy: {aggregate['six_board_observed_energy_J']/1000:.1f} kJ")
    for key,label,color in [('DRAM_read_GB_s','Read','#287d52'),('DRAM_write_GB_s','Write','#b27c20')]:
        axes[1,0].plot(x,[r[key] for r in rows],'o-',label=label,color=color)
    axes[1,0].set_ylabel('Aggregate measured DRAM bandwidth (GB/s)');axes[1,0].legend(fontsize=8)
    for key,label,color in [('NVML_PCIe_RX_reported_kB_s','RX','#287d52'),('NVML_PCIe_TX_reported_kB_s','TX','#b27c20')]:
        axes[1,1].plot(x,[r[key] for r in rows],'o-',label=label,color=color)
    axes[1,1].set_ylabel('Aggregate NVML PCIe rate (reported kB/s)');axes[1,1].legend(fontsize=8)
    for axis in axes.flat:axis.set_xticks(range(1,11));axis.set_xlabel('Fixed minute after warmup')
    quality=data['quality_admission'];phase=data['server_phase_rates']
    state='Quality complete' if quality['full_quality_qualified'] else f"Provisional performance; quality {quality['independently_qualified_cases']}/1501"
    fig.suptitle('Gemma4 31B QAT: native-cast PP6, original near32K prompts\n'+state,fontsize=14,y=.985)
    note=(f"1124.1 TFLOP/s denominator; all communication/waits included. Prompt-only lower credit excludes decode/head and boundary chunks.\n"
          f"Natural-response phase rates: prefill {phase['prefill_tokens_per_server_prefill_second']:,.0f} tok/s; decode excluding first "
          f"{phase['decode_queries_excluding_first_per_server_decode_second']:.2f} tok/s. Final natural reply spans fixed end; six warmups excluded.")
    fig.text(.5,.018,note,ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,.92))
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=160,metadata={'Software':'Gemma SWE retained measurement renderer'});plt.close(fig)
    image_path=root/(stem+'_minutes.png');keep(image_path,buffer.getvalue())
    provenance=dict(audit=str(audit.resolve()),audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        CSV_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),PNG_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),full_quality_qualified=quality['full_quality_qualified'],
        scope='Closed fixed600/all ten minute evidence only. Prefill-only bounds do not bound total MFU above; head/decode excluded. PCIe retains NVML reported units. Six-board energy excludes host.')
    keep(root/(stem+'_figure_provenance.json'),(json.dumps(provenance,indent=2)+'\n').encode())
    print(json.dumps(dict(CSV=str(csv_path.resolve()),PNG=str(image_path.resolve()),aggregate=aggregate)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=Path(__file__).with_name('cast_sustained_diagnostic_closed_audit_v1.json'))
    parser.add_argument('--version',default='v1');args=parser.parse_args();render(args.audit,args.version)
