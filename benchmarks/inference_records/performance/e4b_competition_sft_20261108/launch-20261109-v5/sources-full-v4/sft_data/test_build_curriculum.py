from collections import Counter

from build_curriculum import FAMILY_WEIGHTS, select_mixture


def samples(counts):
    return [dict(source=dict(repo='outside/'+family,instance_id=family+'-'+str(i),
                record_id=family+'-'+str(i),teacher='teacher-'+str(i%2)),axes=dict(family=family))
            for family,count in counts.items() for i in range(count)]


def test_mixture_matches_requested_broad_families_without_duplicate_tasks():
    rows=samples({family:1000 for family in FAMILY_WEIGHTS})
    selected,report=select_mixture(rows,1290,FAMILY_WEIGHTS)
    assert len(selected)==1290
    assert Counter(r['axes']['family'] for r in selected)==Counter(FAMILY_WEIGHTS)
    assert len({r['source']['instance_id'] for r in selected})==1290
    assert selected==select_mixture(list(reversed(rows)),1290,FAMILY_WEIGHTS)[0]
    assert not report['shortfalls']


def test_scarcity_is_reported_while_other_available_tasks_fill_the_budget():
    rows=samples({'routing_lifecycle':3,'general_repair':200})
    selected,report=select_mixture(rows,20,{'routing_lifecycle':9,'general_repair':1})
    assert len(selected)==20
    assert sum(r['axes']['family']=='routing_lifecycle' for r in selected)==3
    assert report['shortfalls']=={'routing_lifecycle':15}
