"""Original TRAIN startup; one ACTING install import route, SUMMARY unchanged."""
import ast
import os
if os.environ.get('GRPO31_CURRENT_DIAGNOSTIC_MANIFEST'):
    try:
        import grpo31_TRAIN7_authority_resume_20261008 as authority
        path=os.environ['GRPO31_CURRENT_DIAGNOSTIC_MANIFEST']
        manifest=authority.preflight(path,runtime=True)
        if manifest['diagnostic_role']=='actor':
            tree,original,_=authority.actor_startup_tree()
            count=0
            for item in ast.walk(tree):
                if isinstance(item,ast.ImportFrom) and item.module=='native_current_head_capture_v1':
                    item.module='grpo31_v5_native_trace_install_resume_20261009_v2';count+=1
            authority.require(count==1,'Exactly one original ACTING native head installer route')
            exec(compile(tree,str(original),'exec'),dict(__file__=str(original),__name__='_TRAIN7_journal_PP1',diagnostic=authority))
        else:
            original=authority.ADAPTERS/'resume_frozen_compactor_activation_site_v1/sitecustomize.py'
            exec(compile(original.read_text(),str(original),'exec'),dict(__file__=str(original),__name__='_TRAIN7_original_PP3_startup'))
    except BaseException as error:
        os.write(2,('TRAIN7 journal startup failed: '+repr(error)+'\n').encode());os._exit(86)
