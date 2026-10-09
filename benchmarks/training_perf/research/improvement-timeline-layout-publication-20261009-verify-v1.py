"""Verify the local metadata publication; browser rendering is a separate check."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time
from urllib.parse import urljoin
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[3]
OUTPUT=ROOT/'benchmarks/results/training_perf'
RESEARCH=ROOT/'benchmarks/training_perf/research'
BASE='http://127.0.0.1:8878/benchmarks/results/training_perf/'


def run():
    started=time.monotonic();pages={}
    for name in ('improvement_timeline.html','improvement_timeline.json','improvement_timeline_details.html'):
        with urlopen(BASE+name,timeout=5) as response:
            assert response.status==200
            raw=response.read(32*2**20+1)
        assert len(raw)<=32*2**20 and raw==(OUTPUT/name).read_bytes(),name
        pages[name]=dict(status=200,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    data=json.loads((OUTPUT/'improvement_timeline.json').read_text());simple=data['simple_overview']
    ids=['small_sft','large_sft','small_grpo','large_grpo']
    assert [p['id'] for p in data['panels']]==ids==[p['id'] for p in simple['recipes']]
    assert data['timezone']==simple['timezone']=='Asia/Kolkata'
    template=(ROOT/'benchmarks/training_perf/simple_improvement_timeline.html').read_text()
    assert template.count('card.append(plot(recipe,')==1 and all(fragment in template for fragment in ("['mfu']","['memory']","['pcie_read','pcie_write']","['power']"))
    assert 'left+(at-xmin)/(xmax-xmin)*(right-left)' in template and 'const domain=plotDomain' in template
    html=(OUTPUT/'improvement_timeline.html').read_text();embedded=html.split('let DATA=',1)[1].split(';\nconst $=',1)[0]
    assert json.loads(embedded)==data and '__DATA__' not in html
    readout='benchmarks/training_perf/research/sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json'
    panel=next(p for p in data['panels'] if p['id']=='large_sft');points=[p for p in panel['events'] if p.get('source_readout')==readout]
    assert len(points)==2 and {p['arm'] for p in points}=={'control','candidate'}
    assert len({p['cohort_id'] for p in points})==1 and panel['default_cohort']==points[0]['cohort_id']
    expected=dict(control=(415.03831147099936,1.9561783591365682),candidate=(206.06895074800013,5.154698727411245))
    for point in points:
        seconds,mfu=expected[point['arm']]
        assert point['metrics']['job_seconds']==seconds and point['metrics']['useful_mfu_pct']==mfu
        assert point['qualification']==dict(numerical=False,pilot=True,broader=False)
        assert point['qualification_utc']=='2026-10-09T12:13:54.376907+00:00' and point['performance_eligible'] is True
        assert point['input_tokens']==58910 and point['target_tokens']==2365 and point['updates']==6
        assert point['scope']=='original6 warm-cache whole child' and point['equivalent_quality_observation'] is None
        assert point['metrics']['job_seconds']!=point['outer_pair_seconds'] and point['evidence']
    old=[p for p in panel['events'] if p.get('source_readout','').endswith('sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json')]
    assert old and all(p['cohort_id']!=points[0]['cohort_id'] for p in old)
    assert any(p['metrics'].get('useful_mfu_pct')==2.557775718615125 for p in old)
    card=next(p for p in simple['recipes'] if p['id']=='large_sft')
    assert len([p for p in card['charts']['mfu']['points'] if 'layout-reuse-readout' in p['label']])==2
    assert max(p['value'] for p in card['charts']['mfu']['best_points'])==expected['candidate'][1]
    assert not any('layout-reuse-readout' in p['label'] for key in ('memory','pcie_read','pcie_write') for p in card['charts'][key]['points'])
    assert all(p['complete_cycle_qualified'] is False for p in simple['recipes'] if p['id'].endswith('grpo'))
    assert not any('Current layout' in w or 'Atomic loader-pair' in w for w in data['warnings']),data['warnings']
    links=sorted({urljoin(BASE+'improvement_timeline.html',e['href']) for e in data['evidence'] if e and e.get('href')})
    failures=[]
    for url in links:
        try:
            with urlopen(Request(url,method='HEAD'),timeout=3) as response:
                if response.status!=200:failures.append(dict(url=url,status=response.status))
        except Exception as error:failures.append(dict(url=url,error=str(error)))
    assert not failures,failures[:10]
    result=dict(status='LOCAL_LAYOUT_PUBLICATION_HTTP_AND_METADATA_PASS',verified_utc=datetime.now(timezone.utc).isoformat(),
        refreshed_utc=data['generated_utc'],refreshed_IST=data['generated_IST'],URL=BASE+'improvement_timeline.html',
        pages=pages,recipe_panels=4,renderer_graph_contract=16,actual_browser_render_verified=False,
        browser_scope='Renderer templates are unchanged; root will inspect actual browser DOM after publication.',
        new_atomic_qualified_points=[dict(arm=p['arm'],at_utc=p['at_utc'],qualification_utc=p['qualification_utc'],whole_child_seconds=p['metrics']['job_seconds'],useful_MFU_pct=p['metrics']['useful_mfu_pct'],evidence_links=len(p['evidence'])) for p in points],
        historical_current_MFU_separate=True,new_DRAM_and_PCIe_measurement_unknown=True,GRPO_complete_cycle_unqualified=True,
        HTTP_evidence_links_checked=len(links),HTTP_failures=failures,warnings=data['warnings'],seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_affinity=sorted(__import__('os').sched_getaffinity(0)),
        framework_imports=0,GPU_calls=0,training_runs=0)
    (OUTPUT/'improvement-timeline-layout-publication-20261009-verification-v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','refreshed_IST','recipe_panels','renderer_graph_contract','HTTP_evidence_links_checked','seconds','peak_RSS_bytes')}))


if __name__=='__main__':run()
