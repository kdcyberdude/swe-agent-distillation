Large SFT only. Local Q/V forward sibling reuse is source-feasible, with at most15,761,408B selected V output atT1924 and no activation retained after the attention forward.

The existing MLP cache cannot be copied unchanged: Q/V use distinct chunk view objects, while K receives the full sequence. Global alternative attention has no V projection. Source counts suggest removing one of five local QKV full-group row-equivalent passes when checkpoint recomputation is included; this is a20% reduction within that component, with whole-training benefit unknown.

The next operation screen must measure actual input aliasing, checkpoint correctness, retained bytes and owned GPU cost before implementation promotion. No GPU dispatch, numerical qualification or hardware-limit conclusion follows from this source audit.
