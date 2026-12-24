import site
import sys
import sysconfig
import json
import os

wandb_run = None
_wandb_mod = None
_fire_steps = []
_fire_series = {}
_MAX_FIRE_POINTS = 200
_FIRE_PLOT_INTERVAL = 1
_fire_call_count = 0

# Takes in the python executable path, the three wandb init strings, and optionally the current run ID
# Returns the ID of the run (either newly created or resumed)
def init(py_exec_path, project, group, name, id = None):

	global wandb_run, _wandb_mod, _fire_steps, _fire_series, _fire_call_count
	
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
		_wandb_mod = wandb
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
	_fire_steps = []
	_fire_series = {}
	_fire_call_count = 0
	if len(run_id) > 0:
		wandb_run = wandb.init(project = project, group = group, name = name, id = run_id, resume = "allow")
	else:
		wandb_run = wandb.init(project = project, group = group, name = name)
	return wandb_run.id

ALLOWED_METRICS = frozenset({
	"Total Timesteps",
	"Total Iterations",
	"SB3 Clip Fraction",
	"Policy Update Magnitude",
	"Policy Loss",
	"Policy Entropy",
	"Mean KL Divergence",
	"All Episode Length",
	"Episode Length",
	"Critic Update Magnitude",
	"Critic Loss",
	"GAE Time",
	"Consumption Time",
	"Collection Time",
	"Collected Timesteps",
	"Clipped Reward Portion",
	"Average Step Reward",
	"Collection Steps/Second",
	"Consumption Steps/Second",
	"Overall Steps/Second",
	"GAE/Returns STD",
	"GAE/Avg Return",
	"GAE/Avg Advantage",
	"GAE/Avg Val Target",
	"GAE/Explained Variance",
	"Policy/Average Reward",
	"Rating/1v1",
	"Rating/2v2",
})

ALLOWED_SINGLE_LEVEL_PREFIXES = (
	"Rewards/",
	"FirePercent/",
)

def filter_metrics(metrics):
	return {
		key: value
		for key, value in metrics.items()
		if key in ALLOWED_METRICS
		or (key.startswith(ALLOWED_SINGLE_LEVEL_PREFIXES) and key.count("/") == 1)
	}

def _record_fire_percent(fire_values, x_value):
	global _fire_steps, _fire_series
	prev_len = len(_fire_steps)
	_fire_steps.append(float(x_value))

	for name in fire_values:
		if name not in _fire_series:
			_fire_series[name] = [0.0] * prev_len

	for name, series in _fire_series.items():
		series.append(float(fire_values.get(name, 0.0)))

	if len(_fire_steps) > _MAX_FIRE_POINTS:
		keep_indices = list(range(0, len(_fire_steps), 2))
		if keep_indices[-1] != len(_fire_steps) - 1:
			keep_indices.append(len(_fire_steps) - 1)
		_fire_steps = [_fire_steps[i] for i in keep_indices]
		for name, series in _fire_series.items():
			_fire_series[name] = [series[i] for i in keep_indices]

def add_metrics(metrics):
	global wandb_run, _fire_call_count
	if wandb_run is None:
		return

	filtered = filter_metrics(metrics)
	fire_values = {}
	payload = {}
	for key, value in filtered.items():
		if key.startswith("FirePercent/"):
			fire_values[key.split("/", 1)[1]] = value
		else:
			payload[key] = value

	if fire_values and _wandb_mod is not None:
		x_val = payload.get("Total Timesteps", len(_fire_steps) + 1)
		_record_fire_percent(fire_values, x_val)
		_fire_call_count += 1
		if _fire_call_count % _FIRE_PLOT_INTERVAL == 0 and _fire_series:
			names = sorted(_fire_series.keys())
			payload["FirePercent"] = _wandb_mod.plot.line_series(
				xs=_fire_steps,
				ys=[_fire_series[name] for name in names],
				keys=names,
				title="FirePercent",
				xname="Total Timesteps",
			)

	if payload:
		wandb_run.log(payload)