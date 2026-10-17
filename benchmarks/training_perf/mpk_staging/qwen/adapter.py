"""CPU control-plane contract for trained Qwen MTP4 and hybrid state.

This is not a neural decoder or GPU executor. Native trained-MTP proposal and
rejection-sampler results are inputs; no alternative sampler is implemented.
Checkpoint handles are opaque executor-owned values, never rounded here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Proposal:
    token_ids: tuple[int, ...]
    trained_layer_indices: tuple[int, ...] = (0, 0, 0, 0)
    method: str = 'mtp'
    predictor: str = 'Qwen3_5MultiTokenPredictor'

    def validate(self):
        if (self.method, self.predictor, self.trained_layer_indices) != (
            'mtp', 'Qwen3_5MultiTokenPredictor', (0, 0, 0, 0)) or len(self.token_ids) != 4:
            raise ValueError('Require the original trained single MTP layer, four sequential steps')
        if any(type(t) is not int or not 0 <= t < 248320 for t in self.token_ids):
            raise ValueError('Invalid original-vocabulary proposal token')


@dataclass(frozen=True)
class StateHandles:
    conv: object
    recurrent: object
    conv_dtype: str = 'bfloat16'
    recurrent_dtype: str = 'float32'

    def validate(self):
        if self.conv_dtype != 'bfloat16' or self.recurrent_dtype != 'float32':
            raise ValueError('Preserve BF16 convolution and FP32 recurrent state')


@dataclass(frozen=True)
class Verification:
    accepted_draft_tokens: int
    sampled_token_ids: tuple[int, ...]
    # The concrete native sampler must record its source and RNG provenance.
    native_sampler_source_sha256: str
    sampling_seed: int


@dataclass(frozen=True)
class CommitPlan:
    request_id: str
    version: int
    consumed_token_ids: tuple[int, ...]
    consumed_positions: tuple[int, ...]
    emitted_token_ids: tuple[int, ...]
    next_pending_token_id: int
    new_computed_tokens: int
    checkpoint_column: int
    invalid_target_KV_positions: tuple[int, ...]
    native_num_accepted_tokens: int
    requires_native_draft_KV_reconciliation: bool = True


class HybridStep:
    """One isolated target-verification transaction for one request/version.

    The anchor is already emitted but not yet consumed by the target. Target
    query inputs are anchor + four proposals. After native verification accepts
    a prefix of a proposals, retain state after anchor + that prefix. The final
    correction/bonus token is emitted, but remains unconsumed for the next step.
    Native `num_accepted_tokens` counts prefix plus correction/bonus: a + 1.
    """
    def __init__(self, request_id, version, computed_tokens, pending_token_id,
                 proposal, base_states, checkpoints, linear_layers):
        proposal.validate()
        if not request_id or version < 0 or not 0 <= computed_tokens <= 32763:
            raise ValueError('A full MTP4 target query needs five positions inside 32K')
        if type(pending_token_id) is not int or not 0 <= pending_token_id < 248320:
            raise ValueError('Invalid pending anchor token')
        expected = set(linear_layers)
        original = {i for i in range(64) if i % 4 != 3}
        if expected != original or set(base_states) != expected or set(checkpoints) != expected:
            raise ValueError('Require all original 48 GDN layers, independently per request')
        for layer in expected:
            base_states[layer].validate()
            if len(checkpoints[layer]) != 5:
                raise ValueError('Need a recurrent/conv checkpoint after each target query input')
            for state in checkpoints[layer]:
                state.validate()
        self.request_id, self.version = request_id, version
        self.computed_tokens, self.anchor = computed_tokens, pending_token_id
        self.proposal = proposal
        self.base_states = dict(base_states)
        self.checkpoints = {k: tuple(v) for k, v in checkpoints.items()}
        self.closed = False
        self._prepared_plan = None

    def prepare(self, result):
        if self.closed:
            raise ValueError('Transaction is already committed or cancelled')
        a = result.accepted_draft_tokens
        if type(a) is not int or not 0 <= a <= 4:
            raise ValueError('Invalid accepted draft prefix length')
        if (len(result.native_sampler_source_sha256) != 64 or
                any(c not in '0123456789abcdef' for c in result.native_sampler_source_sha256) or
                result.sampling_seed not in (42, 43)):
            raise ValueError('Require frozen native sampler provenance and original seed')
        emitted = result.sampled_token_ids
        if len(emitted) != a + 1 or emitted[:a] != self.proposal.token_ids[:a]:
            raise ValueError('Native result must contain accepted prefix plus correction or bonus')
        if any(type(t) is not int or not 0 <= t < 248320 for t in emitted):
            raise ValueError('Invalid sampled vocabulary token')
        consumed = (self.anchor,) + self.proposal.token_ids[:a]
        count = self.computed_tokens + len(consumed)
        if count + 1 > 32768:
            raise ValueError('Correction/bonus would exceed combined32K; use native boundary/stop handling')
        plan = CommitPlan(self.request_id, self.version, consumed,
            tuple(range(self.computed_tokens, count)), emitted, emitted[-1], count, a,
            tuple(range(count, self.computed_tokens + 5)), a + 1)
        self._prepared_plan = plan
        return plan

    def commit(self, plan, *, request_id, version, draft_KV_reconciled=False):
        if self.closed or (request_id, version) != (self.request_id, self.version):
            raise ValueError('Stale, cancelled or cross-request commit')
        if (plan.request_id, plan.version) != (self.request_id, self.version):
            raise ValueError('Plan belongs to a different transaction')
        if plan != self._prepared_plan:
            raise ValueError('Only commit the unchanged prepared native verification result')
        if not draft_KV_reconciled:
            raise ValueError('Executor must reconcile actual trained MTP KV/slot metadata before commit')
        # Recheck structural invariants rather than trusting a constructed plan.
        a = plan.checkpoint_column
        if not 0 <= a <= 4 or plan.consumed_token_ids != (self.anchor,) + self.proposal.token_ids[:a]:
            raise ValueError('Changed accepted target state prefix')
        if plan.new_computed_tokens != self.computed_tokens + a + 1:
            raise ValueError('Changed target consumption count')
        self.closed = True
        return {layer: states[a] for layer, states in self.checkpoints.items()}

    def cancel(self):
        if self.closed:
            raise ValueError('Transaction is already committed or cancelled')
        self.closed = True
        return dict(self.base_states)
