from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rlgym.api import ActionParser, ObsBuilder, RLGym
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
	BACK_WALL_Y,
	BOOST_LOCATIONS,
	BLUE_TEAM,
	CEILING_Z,
	ORANGE_TEAM,
	SIDE_WALL_X,
)
from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition
from rlgym.rocket_league.rlviser import RLViserRenderer
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

try:
	from .export_policy import CarnagePolicy, export_policy
except ImportError:
	from export_policy import CarnagePolicy, export_policy


class CarnageObs(ObsBuilder[str, np.ndarray, GameState, tuple[str, int]]):
	"""DefaultObsPadded(3)-compatible features with two teammate and three opponent slots."""
	def __init__(self) -> None:
		super().__init__()
		self.previous_controls: dict[str, np.ndarray] = {}

	def get_obs_space(self, agent: str) -> tuple[str, int]:
		return "real", 165

	def reset(self, agents, initial_state: GameState, shared_info) -> None:
		self.previous_controls = {agent: np.zeros(8, dtype=np.float32) for agent in agents}

	def build_obs(self, agents, state: GameState, shared_info) -> dict[str, np.ndarray]:
		observations = {}
		for agent in agents:
			car = state.cars[agent]
			inverted = car.team_num == ORANGE_TEAM
			inv = np.array([-1.0, -1.0, 1.0], dtype=np.float32) if inverted else np.ones(3, dtype=np.float32)
			ball = state.ball if not inverted else state.inverted_ball
			pads = state.boost_pad_timers if not inverted else state.inverted_boost_pad_timers
			parts = [
				ball.position * np.array([1 / SIDE_WALL_X, 1 / BACK_WALL_Y, 1 / CEILING_Z], dtype=np.float32),
				ball.linear_velocity / 2300.0,
				ball.angular_velocity / 5.5,
				self.previous_controls.get(agent, np.zeros(8, dtype=np.float32)),
				(pads == 0).astype(np.float32),
				self._car_features(car, inv),
			]
			teammates = []
			opponents = []
			for other_id, other in state.cars.items():
				if other_id == agent:
					continue
				(other_teammates := teammates if other.team_num == car.team_num else opponents).append(
					self._car_features(other, inv)
				)
			# DefaultObsPadded(3): self + two teammate slots + three opponent slots, 19 each.
			while len(teammates) < 2:
				teammates.append(np.zeros(19, dtype=np.float32))
			while len(opponents) < 3:
				opponents.append(np.zeros(19, dtype=np.float32))
			random.shuffle(teammates)
			random.shuffle(opponents)
			parts.extend(teammates[:2])
			parts.extend(opponents[:3])
			observations[agent] = np.concatenate(parts).astype(np.float32)
		return observations

	@staticmethod
	def _car_features(car, inversion: np.ndarray) -> np.ndarray:
		physics = car.physics if np.all(inversion == 1) else car.inverted_physics
		return np.concatenate((
			physics.position * np.array([1 / SIDE_WALL_X, 1 / BACK_WALL_Y, 1 / CEILING_Z], dtype=np.float32),
			physics.forward,
			physics.up,
			physics.linear_velocity / 2300.0,
			physics.angular_velocity / 5.5,
			np.array([
				car.boost_amount / 100.0,
				float(car.on_ground),
				float(car.on_ground or (not car.has_flipped and not car.has_double_jumped and car.air_time_since_jump < 1.25)),
				float(car.is_demoed),
			], dtype=np.float32),
		)).astype(np.float32)


class CarnageActions(ActionParser[str, np.ndarray, np.ndarray, GameState, tuple[str, int]]):
	"""The 54-entry DefaultAction table with its jump actions duplicated."""
	def __init__(self) -> None:
		actions = []
		for throttle in (-1, 0, 1):
			for steer in (-1, 0, 1):
				for boost in (0, 1):
					for handbrake in (0, 1):
						if boost and throttle != 1:
							continue
						actions.append([throttle, steer, 0, steer, 0, 0, boost, handbrake])
		for pitch in (-1, 0, 1):
			for yaw in (-1, 0, 1):
				for roll in (-1, 0, 1):
					for jump in (0, 1):
						for boost in (0, 1):
							if jump and yaw != 0:
								continue
							if pitch == roll == jump == 0:
								continue
							handbrake = jump and (pitch != 0 or yaw != 0 or roll != 0)
							actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
		self.base_actions = np.asarray(actions, dtype=np.float32)
		self.actions = np.concatenate((self.base_actions, self.base_actions[self.base_actions[:, 5] == 1]), axis=0)
		self._previous_controls: dict[str, np.ndarray] = {}

	def reset(self, agents, initial_state, shared_info) -> None:
		self._previous_controls = {agent: np.zeros(8, dtype=np.float32) for agent in agents}

	def get_action_space(self, agent: str) -> tuple[str, int]:
		return "discrete", len(self.actions)

	def reset(self, agents, initial_state, shared_info) -> None:
		pass

	def parse_actions(self, actions, state, shared_info):
		parsed = {}
		for agent, action in actions.items():
			indices = np.asarray(action).reshape(-1).astype(np.int64)
			previous = self._previous_controls.get(agent, np.zeros(8, dtype=np.float32))
			parsed[agent] = np.concatenate((
				np.repeat(previous[None, :], 7, axis=0),
				self.actions[indices[-1]][None, :],
			), axis=0)
			self._previous_controls[agent] = self.actions[indices[-1]].copy()
		return parsed


class NoReward:
	def reset(self, agents, initial_state, shared_info):
		pass

	def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
		return {agent: 0.0 for agent in agents}


class SlowRenderer(RLViserRenderer):
	def __init__(self, speed: float):
		super().__init__(tick_rate=120 * speed / 8)
		self.delay = max(0.0, 8 / (120 * speed) - 1 / (120 * speed))

	def render(self, state, shared_info):
		super().render(state, shared_info)
		if self.delay:
			time.sleep(self.delay)


def run(checkpoint: Path, policy_path: Path, speed: float, steps: int, seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if not policy_path.exists():
		export_policy(checkpoint, policy_path)
	policy = CarnagePolicy().eval()
	policy.load_state_dict(torch.load(policy_path, map_location="cpu", weights_only=True), strict=True)
	actions = CarnageActions()
	if len(actions.actions) != 108:
		raise RuntimeError(f"Expected 108 Carnage actions, got {len(actions.actions)}")
	if len(actions.actions) != policy.seq[-1].out_features:
		raise RuntimeError("Action table and policy output sizes differ")
	env = RLGym(
		state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()),
		obs_builder=CarnageObs(),
		action_parser=actions,
		reward_fn=NoReward(),
		transition_engine=RocketSimEngine(rlbot_delay=False),
		termination_cond=GoalCondition(),
		truncation_cond=NoTouchTimeoutCondition(10),
		renderer=SlowRenderer(speed),
	)
	try:
		observations = env.reset()
		if any(obs.shape != (165,) for obs in observations.values()):
			raise RuntimeError(f"Expected 165-feature observations, got {[obs.shape for obs in observations.values()]}")
		print(f"Watching checkpoint {checkpoint}; {len(observations)} cars; speed={speed}x; tickSkip=8; actionDelay=7")
		for step in range(steps):
			selected = {}
			with torch.inference_mode():
				for agent, observation in observations.items():
					logits = policy(torch.from_numpy(observation).unsqueeze(0))
					selected[agent] = int(logits.argmax(dim=1).item())
			if step < 100:
				print(f"step={step:03d} " + " ".join(f"{agent}={action}" for agent, action in selected.items()))
			observations, _, terminated, truncated = env.step(selected)
			env.render()
			if any(terminated.values()) or any(truncated.values()):
				observations = env.reset()
	finally:
		env.close()


def main() -> None:
	parser = argparse.ArgumentParser(description="Watch Carnage play a rendered 1v1 in RLGym RocketSim")
	parser.add_argument("--checkpoint", type=Path, default=Path(__file__).parents[1] / "build/render-enabled/Release/checkpoints/650083368")
	parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("policy.pt"))
	parser.add_argument("--speed", type=float, default=0.5)
	parser.add_argument("--steps", type=int, default=100000)
	parser.add_argument("--seed", type=int, default=123)
	args = parser.parse_args()
	if not 0 < args.speed <= 1:
		parser.error("--speed must be greater than 0 and at most 1")
	run(args.checkpoint, args.policy, args.speed, args.steps, args.seed)


if __name__ == "__main__":
	main()
