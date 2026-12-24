from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlgym_play.export_policy import CarnagePolicy, export_policy

SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
CEILING_Z = 2044.0
CAR_MAX_SPEED = 2300.0
CAR_MAX_ANG_VEL = 5.5
BOOST_LOCATIONS_AMOUNT = 34
OBS_SIZE = 165
ACTION_COUNT = 108

_POS_SCALE = np.array([1.0 / SIDE_WALL_X, 1.0 / BACK_WALL_Y, 1.0 / CEILING_Z], dtype=np.float32)
_INV_VEC = np.array([-1.0, -1.0, 1.0], dtype=np.float32)


class CarnageActionTable:
    """Exact 108-entry CarnageAction lookup table and DefaultAction legality masks."""

    def __init__(self) -> None:
        actions: list[list[float]] = []

        # Ground controls (same iteration order as DefaultAction.cpp).
        for throttle in (-1.0, 0.0, 1.0):
            for steer in (-1.0, 0.0, 1.0):
                for boost in (0.0, 1.0):
                    for handbrake in (0.0, 1.0):
                        if boost == 1.0 and throttle != 1.0:
                            continue
                        actions.append([throttle, steer, 0.0, steer, 0.0, 0.0, boost, handbrake])

        num_ground = len(actions)

        # Aerial controls (same iteration order as DefaultAction.cpp).
        for pitch in (-1.0, 0.0, 1.0):
            for yaw in (-1.0, 0.0, 1.0):
                for roll in (-1.0, 0.0, 1.0):
                    for jump in (0.0, 1.0):
                        for boost in (0.0, 1.0):
                            if jump == 1.0 and yaw != 0.0:
                                continue
                            if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                                continue
                            handbrake = 1.0 if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)) else 0.0
                            actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])

        base_actions = np.asarray(actions, dtype=np.float32)
        base_ground = np.zeros(len(base_actions), dtype=bool)
        base_air = np.zeros(len(base_actions), dtype=bool)
        base_jump = base_actions[:, 5] > 0.0
        base_boost = base_actions[:, 6] > 0.0

        base_ground[:num_ground] = True
        base_air[num_ground:] = ~base_jump[num_ground:]
        yaw_only_ground = (
            (base_actions[:num_ground, 0] == base_actions[:num_ground, 6])
            & ((base_actions[:num_ground, 3] != 0.0) == (base_actions[:num_ground, 7] != 0.0))
        )
        base_air[:num_ground] = yaw_only_ground

        # CarnageAction duplicates jump-bearing rows while preserving all masks.
        jump_idx = np.flatnonzero(base_jump)
        self.actions = np.concatenate((base_actions, base_actions[jump_idx]), axis=0)
        self.ground_mask = np.concatenate((base_ground, base_ground[jump_idx]), axis=0)
        self.air_mask = np.concatenate((base_air, base_air[jump_idx]), axis=0)
        self.jump_mask = np.concatenate((base_jump, base_jump[jump_idx]), axis=0)
        self.boost_mask = np.concatenate((base_boost, base_boost[jump_idx]), axis=0)

        if len(self.actions) != ACTION_COUNT:
            raise RuntimeError(f"Expected {ACTION_COUNT} actions, got {len(self.actions)}")

    def legal_mask(self, on_ground: bool, boost: float, has_flip_or_jump: bool, is_turtled: bool = False) -> np.ndarray:
        """Return boolean mask over all 108 actions matching DefaultAction::GetActionMaskInto."""
        mask = (self.ground_mask if on_ground else self.air_mask).copy()
        if has_flip_or_jump or is_turtled:
            mask |= self.jump_mask
        if boost <= 0.0:
            mask &= ~self.boost_mask
        return mask


def euler_to_forward_up(yaw: float, pitch: float, roll: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute (forward, up) unit vectors matching RocketSim Angle(yaw, pitch, roll)::ToRotMat()."""
    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    forward = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
    up = np.array([-(sp * cr * cy + sr * sy), -(sp * cr * sy - sr * cy), cp * cr], dtype=np.float32)
    return forward, up


def _vec3(v: Any) -> np.ndarray:
    return np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float32)


def player_on_ground(player: Any) -> bool:
    return int(player.air_state) == 0  # flat.AirState.OnGround == 0


def player_has_flip_or_jump(player: Any) -> bool:
    if player_on_ground(player):
        return True
    if bool(player.has_double_jumped) or bool(player.has_dodged):
        return False
    if not bool(player.has_jumped):
        return True
    return float(player.dodge_timeout) > 0.0


def player_is_demoed(player: Any) -> bool:
    return float(player.demolished_timeout) >= 0.0


def _encode_player(player: Any, inverted: bool) -> np.ndarray:
    phys = player.physics
    pos = _vec3(phys.location)
    vel = _vec3(phys.velocity)
    ang_vel = _vec3(phys.angular_velocity)
    rot = phys.rotation
    forward, up = euler_to_forward_up(float(rot.yaw), float(rot.pitch), float(rot.roll))

    if inverted:
        pos = pos * _INV_VEC
        vel = vel * _INV_VEC
        ang_vel = ang_vel * _INV_VEC
        forward = forward * _INV_VEC
        up = up * _INV_VEC

    flags = np.array(
        [
            float(player.boost) / 100.0,
            float(player_on_ground(player)),
            float(player_has_flip_or_jump(player)),
            float(player_is_demoed(player)),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        (
            pos * _POS_SCALE,
            forward,
            up,
            vel / CAR_MAX_SPEED,
            ang_vel / CAR_MAX_ANG_VEL,
            flags,
        )
    ).astype(np.float32)


def build_carnage_obs(packet: Any, self_index: int, prev_action: np.ndarray) -> np.ndarray:
    """Build DefaultObsPadded(3) 165-float observation vector from an RLBot v5 GamePacket."""
    players = packet.players
    if not (0 <= self_index < len(players)):
        raise IndexError(f"self_index {self_index} out of range for {len(players)} players")

    local_player = players[self_index]
    inverted = int(local_player.team) == 1

    if len(packet.balls) > 0:
        ball_phys = packet.balls[0].physics
        ball_pos = _vec3(ball_phys.location)
        ball_vel = _vec3(ball_phys.velocity)
        ball_ang = _vec3(ball_phys.angular_velocity)
        if inverted:
            ball_pos = ball_pos * _INV_VEC
            ball_vel = ball_vel * _INV_VEC
            ball_ang = ball_ang * _INV_VEC
    else:
        ball_pos = np.zeros(3, dtype=np.float32)
        ball_vel = np.zeros(3, dtype=np.float32)
        ball_ang = np.zeros(3, dtype=np.float32)

    raw_pads = getattr(packet, "boost_pads", ())
    if len(raw_pads) == BOOST_LOCATIONS_AMOUNT:
        pads = np.array([1.0 if pad.is_active else 0.0 for pad in raw_pads], dtype=np.float32)
        if inverted:
            pads = pads[::-1].copy()
    else:
        pads = np.ones(BOOST_LOCATIONS_AMOUNT, dtype=np.float32)

    prev = np.asarray(prev_action, dtype=np.float32).reshape(8)
    parts = [
        ball_pos * _POS_SCALE,
        ball_vel / CAR_MAX_SPEED,
        ball_ang / CAR_MAX_ANG_VEL,
        prev,
        pads,
        _encode_player(local_player, inverted),
    ]

    teammates: list[np.ndarray] = []
    opponents: list[np.ndarray] = []
    for idx, other in enumerate(players):
        if idx == self_index:
            continue
        encoded = _encode_player(other, inverted)
        if int(other.team) == int(local_player.team):
            teammates.append(encoded)
        else:
            opponents.append(encoded)

    # DefaultObsPadded(3): 2 teammate slots + 3 opponent slots, 19 floats each.
    while len(teammates) < 2:
        teammates.append(np.zeros(19, dtype=np.float32))
    while len(opponents) < 3:
        opponents.append(np.zeros(19, dtype=np.float32))

    parts.extend(teammates[:2])
    parts.extend(opponents[:3])

    obs = np.concatenate(parts).astype(np.float32)
    if obs.shape != (OBS_SIZE,):
        raise RuntimeError(f"Expected observation shape ({OBS_SIZE},), got {obs.shape}")
    return obs


def load_carnage_policy(model_path: Path, exported_cache: Path | None = None) -> CarnagePolicy:
    """Load CarnagePolicy from an exported policy.pt, a POLICY.lt archive, or a checkpoint dir."""
    model_path = Path(model_path)
    if model_path.is_dir() or model_path.name == "POLICY.lt":
        target_pt = exported_cache or Path(__file__).resolve().parents[1] / "rlgym_play" / "policy.pt"
        export_policy(model_path, target_pt)
        weights_path = target_pt
    else:
        weights_path = model_path

    policy = CarnagePolicy(input_size=OBS_SIZE, action_count=ACTION_COUNT).eval()
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    policy.load_state_dict(state_dict, strict=True)
    return policy
