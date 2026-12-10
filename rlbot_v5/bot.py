from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlbot import flat
from rlbot.managers import Bot

from rlbot_v5.obs_actions import (
    CarnageActionTable,
    build_carnage_obs,
    load_carnage_policy,
    player_has_flip_or_jump,
    player_on_ground,
)


class CarnageV5Bot(Bot):
    """RLBot v5 agent running Carnage-Lite with tickSkip=8 and actionDelay=7."""

    tick_skip = 8
    action_delay = 7

    def __init__(self, default_agent_id: str | None = "carnage/carnage-lite") -> None:
        super().__init__(default_agent_id=default_agent_id)
        self.action_table = CarnageActionTable()
        model_env = os.environ.get("CARNAGE_POLICY_PATH") or os.environ.get("CARNAGE_CHECKPOINT_PATH")
        model_path = Path(model_env) if model_env else (REPO_ROOT / "rlgym_play" / "policy.pt")
        self.policy = load_carnage_policy(model_path, exported_cache=REPO_ROOT / "rlgym_play" / "policy.pt")

        self.controls = flat.ControllerState()
        self.queued_action = np.zeros(8, dtype=np.float32)
        self.active_action = np.zeros(8, dtype=np.float32)
        self.prev_tick = 0
        self.ticks = -1
        self.update_action = True

    def initialize(self) -> None:
        self.controls = flat.ControllerState()
        self.queued_action = np.zeros(8, dtype=np.float32)
        self.active_action = np.zeros(8, dtype=np.float32)
        self.prev_tick = 0
        self.ticks = -1
        self.update_action = True

    def _select_action(self, packet: flat.GamePacket) -> np.ndarray:
        obs = build_carnage_obs(packet, self.index, self.active_action)
        local = packet.players[self.index]
        mask = self.action_table.legal_mask(
            on_ground=player_on_ground(local),
            boost=float(local.boost),
            has_flip_or_jump=player_has_flip_or_jump(local),
        )
        with torch.inference_mode():
            logits = self.policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0)
            mask_tensor = torch.from_numpy(mask)
            if bool(mask_tensor.any()):
                logits = torch.where(mask_tensor, logits, torch.full_like(logits, -1e9))
            action_idx = int(logits.argmax().item())
        return self.action_table.actions[action_idx].copy()

    def _apply_controls(self, action: np.ndarray) -> None:
        self.active_action = action
        self.controls.throttle = float(action[0])
        self.controls.steer = float(action[1])
        self.controls.pitch = float(action[2])
        self.controls.yaw = float(action[3])
        self.controls.roll = float(action[4])
        self.controls.jump = bool(action[5] > 0.0)
        self.controls.boost = bool(action[6] > 0.0)
        self.controls.handbrake = bool(action[7] > 0.0)

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        if len(packet.balls) == 0 or len(packet.players) <= self.index:
            return self.controls

        cur_tick = int(packet.match_info.frame_num)
        if cur_tick < self.prev_tick:
            # Match restarted cleanly without process restart.
            self.prev_tick = cur_tick
            self.ticks = -1
            self.update_action = True
        else:
            ticks_elapsed = 0 if self.prev_tick == 0 else (cur_tick - self.prev_tick)
            self.prev_tick = cur_tick
            if self.ticks >= 0:
                self.ticks += ticks_elapsed

        if self.update_action:
            self.update_action = False
            self.queued_action = self._select_action(packet)

        if self.ticks == -1 or self.ticks >= (self.action_delay - 1):
            self._apply_controls(self.queued_action)

        if self.ticks == -1 or self.ticks >= self.tick_skip:
            self.ticks = 0
            self.update_action = True

        return self.controls


if __name__ == "__main__":
    CarnageV5Bot().run(wants_match_communications=False, wants_ball_predictions=False)
