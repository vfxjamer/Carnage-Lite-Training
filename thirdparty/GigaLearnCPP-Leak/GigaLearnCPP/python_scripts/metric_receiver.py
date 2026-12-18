import site
import sys
import sysconfig
import json
import os

wandb_run = None

# Takes in the python executable path, the three wandb init strings, and optionally the current run ID
# Returns the ID of the run (either newly created or resumed)
def init(py_exec_path, project, group, name, id = None):

	global wandb_run
	
	# Fix the path of our interpreter so wandb doesn't run RLGym_PPO instead of Python
	# Very strange fix for a very strange problem
	sys.executable = py_exec_path
	
	try:
		site_packages_candidates = [
			sysconfig.get_path("purelib"),
			os.path.join(os.path.dirname(py_exec_path), "Lib", "site-packages"),
		]
		for site_packages_dir in site_packages_candidates:
			if site_packages_dir and os.path.isdir(site_packages_dir) and site_packages_dir not in sys.path:
				site.addsitedir(site_packages_dir)
		import wandb
	except Exception as e:
		raise Exception(f"""
			FAILED to import wandb! Make sure GigaLearnCPP isn't using the wrong Python installation.
			This installation's site packages: {site.getsitepackages()}
			Exception: {repr(e)}"""
		)
	
	print("Calling wandb.init()...")
	run_id = (id or os.environ.get("WANDB_RUN_ID", "")).strip()
	if wandb_run is not None:
		if run_id and getattr(wandb_run, "id", None) == run_id:
			return wandb_run.id
		wandb_run.finish()
		wandb_run = None
	if len(run_id) > 0:
		wandb_run = wandb.init(project = project, group = group, name = name, id = run_id, resume = "allow")
	else:
		wandb_run = wandb.init(project = project, group = group, name = name)
	return wandb_run.id

def add_metrics(metrics):
	global wandb_run
	if wandb_run is not None:
		wandb_run.log(metrics)