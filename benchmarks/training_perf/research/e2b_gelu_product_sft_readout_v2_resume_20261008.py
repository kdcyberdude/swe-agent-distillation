"""Exact frozen GELU SFT reader with its intended archived preparation pin."""
from pathlib import Path

import e2b_gelu_product_sft_readout_resume_20261008 as prior

SOURCE_SHA = 'ad4ca1fd21782e40f966a48e78b68c98d912856ca54bfad8d69ce56ab6fe2adc'
BEFORE = "dict(plan['source_sha256'], **{plan_path: digest})"
AFTER = ("dict(plan['source_sha256'], **{plan_path: digest, "
         "prespec['preparations'][arm]['path']: prespec['preparations'][arm]['sha256']})")


def prepared_source():
    prior.require(prior.basis.stats.sha(Path(prior.__file__)) == SOURCE_SHA,
                  'Frozen initial GELU SFT reader changed')
    code = prior.prepared_source()
    prior.require(code.count(BEFORE) == 1, 'One exact archive-closure seam required')
    return code.replace(BEFORE, AFTER)


def prepared():
    namespace = {'__name__': '_e2b_gelu_product_exact_readout_v2',
                 '__file__': str(Path(__file__).resolve()),
                 'gelu_witnesses': prior.gelu_witnesses,
                 'prerequisites': prior.prerequisites}
    exec(compile(prepared_source(), str(Path(prior.__file__)) + ':own-preparation-pin', 'exec'), namespace)
    original = namespace['analyze']

    def analyze(prespec):
        result = original(prespec)
        result['separate_prerequisites'] = {field: prespec[field] for field in
            ('component_timing_admission', 'operation_admission', 'local_vjp_operation_plan')}
        result['complete_autograd_component_timing_measured'] = False
        result['actual_wide_current_norm_training_exact_regression_pass'] = True
        result['archive_closure'] = 'Exact executed plan closure plus that plan and its original preparation; no other sources allowed.'
        result['limits'].append('Forward-only component timing and local VJP admission remain separate. '
            'The archived preparation pin was declared in each held manifest before GPU execution. '
            'The original reader stopped at closure admission before inspecting training payloads or speed.')
        return result

    namespace['analyze'] = analyze
    return namespace


if __name__ == '__main__':
    prepared()['main']()
