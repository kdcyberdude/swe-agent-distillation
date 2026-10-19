"""Keep native1K/pure-pair arithmetic; issue available prefills before decodes."""
import json

from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE


class PrefillFirstDecodePairsScheduler(DecodePairsScheduler):
    def schedule(self,throttle_prefills=False):
        if json.loads(MODE.read_text()).get('isolated') is True:
            # Stable sorting retains the native cyclic order within each group.
            # The original scheduler still owns eligibility, KV allocation,
            # waiting admission, async bookkeeping and decode coalescing.
            self.running.sort(key=lambda request:request.num_computed_tokens>=request.num_prompt_tokens)
        return super().schedule(throttle_prefills)
