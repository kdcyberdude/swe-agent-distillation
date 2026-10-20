"""Watch native scoring and strict matched longer33-cache endpoint comparison."""
try:
    from .large_sft50_cache33_quality_source import retarget
except ImportError:
    from large_sft50_cache33_quality_source import retarget
source=retarget('large_sft50_watch_long_eval_seed7_v1.py')
if __name__=='__main__':exec(compile(source,__file__+':same_quality_watcher_new_labels_and_reader','exec'),globals())
