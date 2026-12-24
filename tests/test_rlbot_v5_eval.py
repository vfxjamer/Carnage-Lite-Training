from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlbot_v5.elo_math import (
    MatchRecord,
    elo_to_1v1_rank,
    load_roster,
    sequential_anchor_elo,
    solve_anchor_mle_elo,
    summarize_by_tier,
)
from rlbot_v5.eval_elo import filter_opponents, resolve_opponent_toml
from rlbot_v5.rocketsim_server import is_opponent_launchable, parse_state_line
from rlbot_v5.tiered_eval import append_tiered_history, group_opponents_by_tier, run_progressive_gauntlet
from rlbot_v5.obs_actions import (
    ACTION_COUNT,
    CarnageActionTable,
    OBS_SIZE,
    build_carnage_obs,
    euler_to_forward_up,
    load_carnage_policy,
)
from rlgym_play.export_policy import CarnagePolicy


def _vec3(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def _rot(yaw: float, pitch: float, roll: float) -> SimpleNamespace:
    return SimpleNamespace(yaw=yaw, pitch=pitch, roll=roll)


def _make_player(
    team: int,
    pos: tuple[float, float, float],
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ang: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ypr: tuple[float, float, float] = (0.0, 0.0, 0.0),
    boost: float = 50.0,
    air_state: int = 0,
    has_jumped: bool = False,
    has_double_jumped: bool = False,
    has_dodged: bool = False,
    dodge_timeout: float = -1.0,
    demolished_timeout: float = -1.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        team=team,
        boost=boost,
        air_state=air_state,
        has_jumped=has_jumped,
        has_double_jumped=has_double_jumped,
        has_dodged=has_dodged,
        dodge_timeout=dodge_timeout,
        demolished_timeout=demolished_timeout,
        physics=SimpleNamespace(
            location=_vec3(*pos),
            velocity=_vec3(*vel),
            angular_velocity=_vec3(*ang),
            rotation=_rot(*ypr),
        ),
    )


class TestRLBotV5Eval(unittest.TestCase):
    def test_action_table_and_masks(self) -> None:
        table = CarnageActionTable()
        self.assertEqual(table.actions.shape, (ACTION_COUNT, 8))
        # No boost, airborne, no flip -> cannot choose boost or jump actions.
        mask_no_boost_no_flip = table.legal_mask(on_ground=False, boost=0.0, has_flip_or_jump=False)
        self.assertTrue(mask_no_boost_no_flip.any())
        self.assertFalse((table.actions[mask_no_boost_no_flip, 5] > 0.0).any())
        self.assertFalse((table.actions[mask_no_boost_no_flip, 6] > 0.0).any())
        # Grounded with boost + flip allows jump & boost actions.
        mask_full = table.legal_mask(on_ground=True, boost=100.0, has_flip_or_jump=True)
        self.assertTrue((table.actions[mask_full, 5] > 0.0).any())
        self.assertTrue((table.actions[mask_full, 6] > 0.0).any())

    def test_euler_forward_up_matches_rocketsim(self) -> None:
        fwd, up = euler_to_forward_up(0.0, 0.0, 0.0)
        np.testing.assert_allclose(fwd, [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-6)

        fwd90, up90 = euler_to_forward_up(math.pi / 2, 0.0, 0.0)
        np.testing.assert_allclose(fwd90, [0.0, 1.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(up90, [0.0, 0.0, 1.0], atol=1e-5)

        fwd_up, up_pitch = euler_to_forward_up(0.0, math.pi / 2, 0.0)
        np.testing.assert_allclose(fwd_up, [0.0, 0.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(up_pitch, [-1.0, 0.0, 0.0], atol=1e-5)

    def test_obs_shape_inversion_and_flip_reset(self) -> None:
        pads = [SimpleNamespace(is_active=(i == 0)) for i in range(34)]
        ball = SimpleNamespace(
            physics=SimpleNamespace(
                location=_vec3(1024.0, 2560.0, 1022.0),
                velocity=_vec3(1150.0, -1150.0, 0.0),
                angular_velocity=_vec3(2.75, 0.0, -2.75),
            )
        )
        blue = _make_player(
            team=0,
            pos=(512.0, -1024.0, 200.0),
            air_state=4,  # InAir with flip reset (has_jumped=False, has_double_jumped=False)
            has_jumped=False,
        )
        orange = _make_player(
            team=1,
            pos=(-512.0, 1024.0, 200.0),
            ypr=(math.pi, 0.0, 0.0),
            boost=0.0,
            air_state=0,
        )
        packet = SimpleNamespace(players=[blue, orange], balls=[ball], boost_pads=pads)
        prev = np.zeros(8, dtype=np.float32)

        obs_blue = build_carnage_obs(packet, self_index=0, prev_action=prev)
        obs_orange = build_carnage_obs(packet, self_index=1, prev_action=prev)

        self.assertEqual(obs_blue.shape, (OBS_SIZE,))
        self.assertEqual(obs_orange.shape, (OBS_SIZE,))
        # Ball X/Y invert between Blue and Orange views while Z stays positive.
        self.assertAlmostEqual(float(obs_blue[0]), -float(obs_orange[0]), places=5)
        self.assertAlmostEqual(float(obs_blue[1]), -float(obs_orange[1]), places=5)
        self.assertAlmostEqual(float(obs_blue[2]), float(obs_orange[2]), places=5)
        # Boost pad 0 active for Blue maps to pad 33 for Orange.
        self.assertEqual(float(obs_blue[17]), 1.0)
        self.assertEqual(float(obs_orange[17 + 33]), 1.0)
        # Flip reset active for Blue player (self slot ends at index 17+34+19=70 -> flags at 66..69).
        self.assertEqual(float(obs_blue[68]), 1.0)  # HasFlipOrJump
        # Teammate padding (70..108) is all zeros in 1v1; second & third opponent slots (127..165) are zero.
        np.testing.assert_allclose(obs_blue[70:108], np.zeros(38, dtype=np.float32))
        np.testing.assert_allclose(obs_blue[127:165], np.zeros(38, dtype=np.float32))

    def test_roster_and_elo_math(self) -> None:
        roster = load_roster(REPO_ROOT / "rlbot_v5" / "roster.toml")
        self.assertEqual(len(roster), 20)
        self.assertEqual(len({o.key for o in roster}), 20)
        tagged_only = filter_opponents(roster, tiers=None, names_or_keys=None, include_non_1v1_tagged=False)
        self.assertEqual(len(tagged_only), 18)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "Botpack" / "RLBot-Beast" / "beastbot" / "beast.bot.toml"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('[settings]\nagent_id = "eastvillage/beast/v2.3.0"\n', encoding="utf-8")
            self.assertEqual(resolve_opponent_toml(roster[0], root), target)

        matches = [
            MatchRecord("a", "A", "silver", 450.0, 0, 5, 1),
            MatchRecord("b", "B", "gold", 650.0, 1, 4, 2),
            MatchRecord("c", "C", "diamond", 1050.0, 0, 1, 4),
            MatchRecord("d", "D", "platinum", 850.0, 1, 3, 2),
        ]
        seq, hist = sequential_anchor_elo(matches, initial_elo=800.0)
        mle = solve_anchor_mle_elo(matches)
        summary = summarize_by_tier(matches)
        self.assertEqual(len(hist), 4)
        self.assertTrue(750.0 < mle < 1050.0)
        self.assertAlmostEqual(float(summary["diamond"]["win_rate"]), 0.0)
        self.assertGreater(seq, 800.0)

        # Edge monotonicity: 0W-1D-9L must never score below 0W-0D-10L, and ratings stay in [0, 3000].
        all_losses = [MatchRecord("b", "Beast", "silver", 314.0, 0, 0, 1)] * 5 + [
            MatchRecord("t", "Tensor", "silver", 238.0, 0, 0, 1)
        ] * 5
        one_draw = [MatchRecord("b", "Beast", "silver", 314.0, 0, 0, 1)] * 5 + [
            MatchRecord("t", "Tensor", "silver", 238.0, 0, 0, 1)
        ] * 4 + [MatchRecord("t", "Tensor", "silver", 238.0, 0, 0, 0)]
        one_win = [MatchRecord("b", "Beast", "silver", 314.0, 0, 0, 1)] * 5 + [
            MatchRecord("t", "Tensor", "silver", 238.0, 0, 0, 1)
        ] * 4 + [MatchRecord("t", "Tensor", "silver", 238.0, 0, 1, 0)]
        elo_0 = solve_anchor_mle_elo(all_losses)
        elo_d = solve_anchor_mle_elo(one_draw)
        elo_w = solve_anchor_mle_elo(one_win)
        self.assertGreaterEqual(elo_0, 0.0)
        self.assertLessEqual(elo_0, elo_d)
        self.assertLessEqual(elo_d, elo_w)
        self.assertLessEqual(elo_w, 3000.0)

        from rlbot_v5.tiered_eval import build_parser
        parsed = build_parser().parse_args([
            "--arena-bin", "Carnage",
            "--policy", "p",
            "--botpack-dir", "b",
            "--out-json", "o.json",
        ])
        self.assertEqual(parsed.games_per_opponent, 50)

    def test_policy_checkpoint_load_and_infer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = Path(tmp) / "policy.pt"
            model = CarnagePolicy().eval()
            torch.save(model.state_dict(), pt_path)
            loaded = load_carnage_policy(pt_path)
            out = loaded(torch.zeros((1, OBS_SIZE), dtype=torch.float32))
            self.assertEqual(tuple(out.shape), (1, ACTION_COUNT))

    def test_tiered_progression_stops_on_failed_tier(self) -> None:
        roster = load_roster(REPO_ROOT / "rlbot_v5" / "roster.toml")
        tagged = filter_opponents(roster, tiers=None, names_or_keys=None, include_non_1v1_tagged=False)
        groups = group_opponents_by_tier(tagged)
        self.assertEqual([tier for tier, _ in groups], ["silver", "gold", "platinum", "diamond", "grand_champ", "ssl"])

        # Win Silver (450), win Gold (650), lose Platinum (850) -> stops before Diamond/GC/SSL.
        played_tiers: list[str] = []

        def fake_match(opp, _team: int) -> tuple[int, int]:
            played_tiers.append(opp.tier)
            if opp.tier in ("silver", "gold"):
                return (4, 1)
            return (1, 4)

        res = run_progressive_gauntlet(groups, fake_match, games_per_opponent=2)
        self.assertTrue(res["handled"])
        self.assertEqual(res["highest_tier_cleared"], "gold")
        self.assertEqual(res["highest_tier_index"], 2)
        self.assertEqual(res["frontier_tier"], "platinum")
        self.assertEqual(res["frontier_tier_index"], 3)
        self.assertEqual(res["rank"], elo_to_1v1_rank(float(res["new_rating"])))
        self.assertIn(str(res["rank"]), str(res["summary"]))
        self.assertEqual(set(played_tiers), {"silver", "gold", "platinum"})
        self.assertGreater(float(res["new_rating"]), 650.0)
        self.assertLess(float(res["new_rating"]), 950.0)

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            append_tiered_history(results_dir, 5_000_000, res)
            csv_text = (results_dir / "tiered_elo_history.csv").read_text(encoding="utf-8")
            self.assertIn("rank", csv_text.splitlines()[0])
            self.assertIn(str(res["rank"]), csv_text.splitlines()[1])

    def test_elo_to_1v1_rank_matches_calibrated_brackets(self) -> None:
        self.assertEqual(elo_to_1v1_rank(238.0), "Silver 1")
        self.assertEqual(elo_to_1v1_rank(314.0), "Silver 2")
        self.assertEqual(elo_to_1v1_rank(537.0), "Gold 2")
        self.assertEqual(elo_to_1v1_rank(625.0), "Gold 3")
        self.assertEqual(elo_to_1v1_rank(717.0), "Platinum 2")
        self.assertEqual(elo_to_1v1_rank(837.0), "Diamond 1")
        self.assertEqual(elo_to_1v1_rank(899.0), "Diamond 2")
        self.assertEqual(elo_to_1v1_rank(1075.0), "Champion 2")
        self.assertEqual(elo_to_1v1_rank(1100.0), "Champion 3")
        self.assertEqual(elo_to_1v1_rank(1200.0), "Grand Champion 1")
        self.assertEqual(elo_to_1v1_rank(1258.0), "Grand Champion 2")
        self.assertEqual(elo_to_1v1_rank(1285.0), "Grand Champion 2")
        self.assertEqual(elo_to_1v1_rank(1680.0), "Supersonic Legend")
        self.assertEqual(elo_to_1v1_rank(1740.0), "Supersonic Legend")

    def test_launchable_resolution_for_linux_bots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Empty run_command with bot.py (TensorBot style) -> launchable.
            t_dir = root / "tensor"
            t_dir.mkdir()
            (t_dir / "bot.py").write_text("print('ok')\n", encoding="utf-8")
            t_toml = t_dir / "bot.toml"
            t_toml.write_text('[settings]\nname = "TensorBot"\n', encoding="utf-8")
            ok_tensor, reason_tensor = is_opponent_launchable(t_toml, platform_name="posix")
            self.assertTrue(ok_tensor, reason_tensor)

            # Missing relative venv python -> falls back cleanly to active interpreter.
            b_dir = root / "beast"
            b_dir.mkdir()
            (b_dir / "beastbot.py").write_text("print('ok')\n", encoding="utf-8")
            b_toml = b_dir / "beast.bot.toml"
            b_toml.write_text('[settings]\nname = "Beast"\nrun_command = "..\\\\venv\\\\Scripts\\\\python beastbot.py"\n', encoding="utf-8")
            ok_beast, reason_beast = is_opponent_launchable(b_toml, platform_name="posix")
            self.assertTrue(ok_beast, reason_beast)

            # Unbuilt native binary (`./GGLBot`) -> skipped cleanly instead of crashing gauntlet.
            c_dir = root / "chronos"
            c_dir.mkdir()
            c_toml = c_dir / "bot.toml"
            c_toml.write_text('[settings]\nname = "Chronos"\nrun_command_linux = "./GGLBot"\n', encoding="utf-8")
            ok_chronos, reason_chronos = is_opponent_launchable(c_toml, platform_name="posix")
            self.assertFalse(ok_chronos)
            self.assertIn("GGLBot", reason_chronos)

            # Shell wrapper around unbuilt GGLBot (`bash -lc ./run.sh`) -> skipped cleanly.
            r_dir = root / "rain"
            r_dir.mkdir()
            (r_dir / "run.sh").write_text('#!/usr/bin/env bash\nexec "$SCRIPT_DIR/GGLBot" "$@"\n', encoding="utf-8")
            r_toml = r_dir / "bot.toml"
            r_toml.write_text('[settings]\nname = "Rain"\nrun_command_linux = "bash -lc ./run.sh"\n', encoding="utf-8")
            ok_rain, reason_rain = is_opponent_launchable(r_toml, platform_name="posix")
            self.assertFalse(ok_rain)
            self.assertIn("GGLBot", reason_rain)

    def test_arena_host_wire_parse(self) -> None:
        pads = " ".join("1 0.00000" for _ in range(34))
        car = " ".join(["0.0"] * 12 + ["33.0", "0", "-1.0", "-1.0", "0", "0", "0", "0"])
        line = f"S 12 0.10000 1 0 0 0 92.75 100 0 0 0 0 0|{pads}|{car}|{car}"
        wire = parse_state_line(line)
        self.assertEqual(wire.frame_num, 12)
        self.assertEqual(wire.blue_goals, 1)
        self.assertEqual(wire.orange_goals, 0)
        self.assertEqual(len(wire.boost_pads), 34)
        self.assertAlmostEqual(wire.cars[0].boost, 33.0)


if __name__ == "__main__":
    unittest.main()
