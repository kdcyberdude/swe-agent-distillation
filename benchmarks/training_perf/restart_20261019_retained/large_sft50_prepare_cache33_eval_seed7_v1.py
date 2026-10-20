"""Original common-native scorer for the exact longer33-cache adapters."""
try:
    from .large_sft50_cache33_quality_source import quality_sources,retarget
except ImportError:
    from large_sft50_cache33_quality_source import quality_sources,retarget
source=retarget('large_sft50_prepare_long_eval_seed7_v1.py')
if __name__=='__main__':exec(compile(source,__file__+':same_retained_scoring_new_closed_producer','exec'),globals())
