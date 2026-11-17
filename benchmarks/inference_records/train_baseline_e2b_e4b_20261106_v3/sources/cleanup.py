"""Stop only containers carrying this campaign's exact owned label."""
import subprocess
ids=subprocess.check_output(['docker','ps','-aq','--filter','label=gemma_eval_campaign=train_baseline_20261106_v3'],text=True).split()
if ids:subprocess.run(['docker','rm','-f',*ids],timeout=40)
