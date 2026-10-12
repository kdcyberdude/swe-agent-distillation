"""Original six-rank lifecycle, sampler and lease checks; zero-update diagnostic."""
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v1')
old=__import__('grpo-fullcycle-root-default-20261011-baseline32k-small-sft-controller-profile-v6')
EDITS=[("all(len(r['rows']) == 2 and r['rows'][1]['optimizer_step'] == 1 for r in results)",
    "all(len(r['rows']) == 1 and r['rows'][0]['optimizer_step'] == 0 and r['rows'][0]['preclip'] is True\n        and r['all6_preclip_frontier_complete'] and r['cleanup_complete'] and not r['restoration_errors']\n        and r['capture_complete'] and not r['capture_errors'] for r in results)",1),
    ('full_training_fit=passed','full_training_fit=False, native_capture_complete=passed, useful_MFU=None, optimizer_steps=0',1),
    ('                time.sleep(.2)\n',
     "                if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > plan['cost']['owned_output_max_bytes']:\n                    reason = 'owned_output_limit'\n                    break\n                time.sleep(.2)\n",1)]
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY))
if __name__=='__main__':main()
