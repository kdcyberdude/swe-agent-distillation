"""Keep GPU activities and native CPU correlations without loading full traces."""
import collections
import json
from pathlib import Path
import re


def events(file,chunk=2**20):
    assert 0<chunk<=2**20
    buffer=file.read(chunk);marker=re.search(r'"traceEvents"\s*:\s*\[',buffer)
    assert marker,'Bounded trace header'
    header=json.loads(buffer[:marker.end()]+']}');cursor=marker.end();decoder=json.JSONDecoder()
    yield 'header',header
    whitespace=re.compile(r'[\s,]*')
    while True:
        while True:
            cursor=whitespace.match(buffer,cursor).end()
            if cursor<len(buffer):break
            more=file.read(chunk);assert more,'Incomplete event array'
            buffer=buffer[cursor:]+more;cursor=0
        if buffer[cursor]==']':return
        while True:
            try:row,end=decoder.raw_decode(buffer,cursor);break
            except json.JSONDecodeError:
                more=file.read(chunk);assert more,'Incomplete event JSON'
                buffer=buffer[cursor:]+more;cursor=0
                assert len(buffer)<=16*2**20,'Single-event bound'
        yield 'event',row;cursor=end
        if cursor>chunk:buffer=buffer[cursor:];cursor=0


def read(path):
    kept=[];counts=collections.Counter();header=None
    with Path(path).open() as file:
        for kind,row in events(file):
            if kind=='header':header=row;continue
            cat=row.get('cat');counts[cat]+=1
            if cat in ('kernel','gpu_memcpy','gpu_memset','user_annotation') or (
                    cat=='cpu_op' and row.get('name')=='_C::marlin_gemm'):
                kept.append(row)
    assert header is not None
    return {**header,'traceEvents':kept},dict(records_scanned=sum(counts.values()),records_retained=len(kept),
        categories_scanned=dict(counts),CUDA_runtime_driver_flow_and_GPU_annotation_mirrors_omitted=True)
