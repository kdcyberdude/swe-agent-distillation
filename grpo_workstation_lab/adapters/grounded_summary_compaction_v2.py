"""Accept a whole JSON code fence; retain the v1 source evidence safeguards."""
import re
from types import FunctionType

import grounded_summary_compaction_v1 as frozen

KIND, RECEIPTS = frozen.KIND, frozen.RECEIPTS
evidence_catalog = frozen.evidence_catalog
decode_memory = frozen.decode_memory
render_memory = frozen.render_memory
MEMORY_MAX_TOKENS = 8192
PROPOSAL_MAX_TOKENS = 2048


def normalize_proposal(proposal):
    if isinstance(proposal, str):
        match = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", proposal,
                             flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1)
    return proposal


def select_memory(proposal, catalog, required, previous=(), *, fits=lambda text: True):
    return frozen.select_memory(normalize_proposal(proposal), catalog, required, previous, fits=fits)


def grounded_incremental(original, manager, full, entries, *, source_begin, source_end):
    # Proposal generation and rendered evidence have separate bounds. The former
    # contains at most 16 IDs; protected real observations can need more tokens.
    memory_cap = getattr(manager, "grounded_memory_max_tokens", manager.summary_max_tokens)
    def bounded_select(proposal, catalog, required, previous=(), *, fits):
        def memory_fits(text):
            count, _ = manager.tokenize([{"role": "user", "content": text}], tools=False)
            return count <= memory_cap
        memory, proof = select_memory(proposal, catalog, required, previous, fits=memory_fits)
        proof.update(rendered_memory_max_tokens=memory_cap,
                     proposal_max_tokens=manager.summary_max_tokens)
        return memory, proof
    function = FunctionType(frozen.grounded_incremental.__code__,
        {**frozen.__dict__, "select_memory": bounded_select})
    return function(original, manager, full, entries, source_begin=source_begin, source_end=source_end)


def install_grounded_compaction(competition):
    install = FunctionType(frozen.install_grounded_compaction.__code__,
        {**frozen.__dict__, "grounded_incremental": grounded_incremental})
    inherited = install(competition)
    class GroundedCompetition32k(inherited):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.grounded_memory_max_tokens = MEMORY_MAX_TOKENS
    return GroundedCompetition32k
