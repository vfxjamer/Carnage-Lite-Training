from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlbot_v5.elo_math import (
    BotOpponent,
    MatchRecord,
    load_roster,
    sequential_anchor_elo,
    solve_anchor_mle_elo,
    summarize_by_tier,
)
from rlbot_v5.obs_actions import CarnageActionTable, OBS_SIZE, load_carnage_policy

DEFAULT_ROSTER_PATH = Path(__file__).with_name("roster.toml")
DEFAULT_CARNAGE_TOML = Path(__file__).with_name("bot.toml")
DEFAULT_RESULTS_DIR = Path(__file__).with_name("results")


def index_botpack_by_agent_id(botpack_dir: Path) -> dict[str, Path]:
    """Scan a local RLBot v5 BotPack tree for *.bot.toml files keyed by normalized agent_id."""
    index: dict[str, Path] = {}
    if not botpack_dir.exists():
        return index
    for toml_path in botpack_dir.rglob("*bot.toml"):
        try:
            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        agent_id = str(data.get("settings", {}).get("agent_id", "")).strip().lower()
        if agent_id and agent_id not in index:
            index[agent_id] = toml_path
    return index


def resolve_opponent_toml(
    opponent: BotOpponent,
    botpack_dir: Path | None,
    agent_id_index: dict[str, Path] | None = None,
) -> Path | None:
    """Resolve an opponent's bot.toml inside a local RLBot v5 BotPack directory."""
    if botpack_dir is None:
        return None
    rel = Path(opponent.bot_toml)
    candidates = [botpack_dir / rel]
    if len(rel.parts) > 1 and rel.parts[0].lower() == "botpack":
        candidates.append(botpack_dir / Path(*rel.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if agent_id_index is not None:
        return agent_id_index.get(opponent.agent_id.strip().lower())
    return None


def filter_opponents(
    opponents: Sequence[BotOpponent],
    tiers: Sequence[str] | None,
    names_or_keys: Sequence[str] | None,
    include_non_1v1_tagged: bool,
) -> list[BotOpponent]:
    tier_set = {t.strip().lower() for t in tiers} if tiers else None
    key_set = {n.strip().lower() for n in names_or_keys} if names_or_keys else None
    selected: list[BotOpponent] = []
    for opp in opponents:
        if not include_non_1v1_tagged and not opp.supports_1v1_tag and not key_set:
            continue
        if tier_set and opp.tier.lower() not in tier_set:
            continue
        if key_set and opp.key.lower() not in key_set and opp.name.lower() not in key_set:
            continue
        selected.append(opp)
    return selected


def run_dry_run(
    policy_path: Path,
    opponents: Sequence[BotOpponent],
    botpack_dir: Path | None,
    games_per_opponent: int,
) -> int:
    """Validate policy weights, 108-action mask, and BotPack bot.toml resolution without Rocket League."""
    policy = load_carnage_policy(policy_path, exported_cache=REPO_ROOT / "rlgym_play" / "policy.pt")
    table = CarnageActionTable()
    dummy_obs = torch.zeros((1, OBS_SIZE), dtype=torch.float32)
    with torch.inference_mode():
        logits = policy(dummy_obs).squeeze(0)
    mask = torch.from_numpy(table.legal_mask(on_ground=True, boost=50.0, has_flip_or_jump=True))
    masked_logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
    action_idx = int(masked_logits.argmax().item())
    print(f"[dry-run] Loaded CarnagePolicy from {policy_path} (obs={OBS_SIZE}, actions={len(table.actions)}, sample_idx={action_idx})")

    idx_map = index_botpack_by_agent_id(botpack_dir) if botpack_dir else {}
    resolved_count = 0
    print(f"[dry-run] Selected {len(opponents)} opponents x {games_per_opponent} games = {len(opponents) * games_per_opponent} 1v1 matches:")
    for opp in opponents:
        resolved = resolve_opponent_toml(opp, botpack_dir, idx_map)
        if resolved is not None:
            resolved_count += 1
        tag_note = "" if opp.supports_1v1_tag else " [no-1v1-tag]"
        status = str(resolved) if resolved else ("<no --botpack-dir>" if botpack_dir is None else "<missing in botpack-dir>")
        print(f"  - [{opp.tier:11s}] {opp.name:20s} ({opp.agent_id:30s}, anchor={opp.anchor_elo:.0f}){tag_note} -> {status}")

    if botpack_dir is not None:
        print(f"[dry-run] Resolved {resolved_count}/{len(opponents)} opponent bot.toml files under {botpack_dir}")
    return 0


def _team_goals(packet: object) -> tuple[int, int]:
    teams = {int(t.team_index): int(t.score) for t in packet.teams}  # type: ignore[attr-defined]
    return teams.get(0, 0), teams.get(1, 0)


def run_rlbot_gauntlet(
    args: argparse.Namespace,
    opponents: Sequence[BotOpponent],
) -> int:
    try:
        from rlbot import flat
        from rlbot.config import load_player_config
        from rlbot.managers import MatchManager
    except ImportError as exc:
        print(
            "RLBot v5 Python package (`rlbot`) is not installed in this environment.\n"
            "Install it on the evaluation PC with: py -m pip install rlbot\n"
            f"Import error: {exc}",
            file=sys.stderr,
        )
        return 1

    if args.botpack_dir is None or not args.botpack_dir.exists():
        print("Pass a valid --botpack-dir pointing to your RLBot v5 BotPack folder.", file=sys.stderr)
        return 1

    # Ensure Carnage policy archive is exported once and passed directly to spawned Carnage processes.
    export_target = REPO_ROOT / "rlgym_play" / "policy.pt"
    load_carnage_policy(args.policy, exported_cache=export_target)
    resolved_policy = str(
        export_target
        if (args.policy.is_dir() or args.policy.name == "POLICY.lt")
        else args.policy.resolve()
    )
    os.environ["CARNAGE_POLICY_PATH"] = resolved_policy

    idx_map = index_botpack_by_agent_id(args.botpack_dir)
    matchups: list[tuple[BotOpponent, Path]] = []
    missing: list[BotOpponent] = []
    for opp in opponents:
        resolved = resolve_opponent_toml(opp, args.botpack_dir, idx_map)
        if resolved is None:
            missing.append(opp)
        else:
            matchups.append((opp, resolved))

    if missing:
        print("Warning: skipping missing opponents not found in BotPack:")
        for opp in missing:
            print(f"  - {opp.name} ({opp.agent_id}, expected {opp.bot_toml})")
    if not matchups:
        print("No runnable opponents resolved.", file=sys.stderr)
        return 1

    launcher_map = {
        "steam": flat.Launcher.Steam,
        "epic": flat.Launcher.Epic,
        "custom": flat.Launcher.Custom,
        "nolaunch": flat.Launcher.NoLaunch,
    }
    launcher = launcher_map[args.launcher.lower()]

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "elo_matches.csv"
    summary_path = args.results_dir / "elo_summary.json"

    records: list[MatchRecord] = []
    server_path = args.server_path if args.server_path else None

    with MatchManager(server_path) as manager:
        manager.ensure_server_started()
        manager.connect_and_run(
            wants_match_communications=False,
            wants_ball_predictions=False,
            close_between_matches=False,
            background_thread=True,
        )

        for opp, opp_toml in matchups:
            for game_idx in range(args.games_per_opponent):
                carnage_team = game_idx % 2
                opp_team = 1 - carnage_team
                carnage_cfg = load_player_config(args.carnage_toml, carnage_team)
                if hasattr(carnage_cfg.variety, "environment"):
                    carnage_cfg.variety.environment = [
                        *(getattr(carnage_cfg.variety, "environment", []) or []),
                        flat.EnvironmentVariable("CARNAGE_POLICY_PATH", resolved_policy),
                    ]
                opp_cfg = load_player_config(opp_toml, opp_team)
                players = [carnage_cfg, opp_cfg] if carnage_team == 0 else [opp_cfg, carnage_cfg]

                match_cfg = flat.MatchConfiguration(
                    launcher=launcher,
                    launcher_arg=args.launcher_arg,
                    auto_start_agents=True,
                    wait_for_agents=True,
                    existing_match_behavior=flat.ExistingMatchBehavior.Restart,
                    game_map_upk=args.map_upk,
                    game_mode=getattr(flat.GameMode, "Soccar", getattr(flat.GameMode, "Soccer", None)),
                    skip_replays=args.skip_replays,
                    instant_start=args.instant_start,
                    enable_state_setting=False,
                    player_configurations=players,
                )

                print(f"[match] Carnage (team {carnage_team}) vs {opp.name} [{opp.tier}, anchor={opp.anchor_elo:.0f}]")
                manager.start_match(match_cfg, ensure_server_started=False)

                deadline = time.monotonic() + args.max_match_seconds
                while manager.packet is None or manager.packet.match_info.match_phase != flat.MatchPhase.Ended:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Match vs {opp.name} exceeded {args.max_match_seconds}s timeout")
                    time.sleep(0.5)

                blue_goals, orange_goals = _team_goals(manager.packet)
                carnage_goals = blue_goals if carnage_team == 0 else orange_goals
                opp_goals = orange_goals if carnage_team == 0 else blue_goals
                records.append(
                    MatchRecord(
                        opponent_key=opp.key,
                        opponent_name=opp.name,
                        tier=opp.tier,
                        anchor_elo=opp.anchor_elo,
                        carnage_team=carnage_team,
                        carnage_goals=carnage_goals,
                        opponent_goals=opp_goals,
                    )
                )
                seq_elo, _ = sequential_anchor_elo(records, initial_elo=args.initial_elo, k_factor=args.k_factor)
                print(
                    f"[result] Carnage {carnage_goals} - {opp_goals} {opp.name} | "
                    f"seq_elo={seq_elo:.1f}"
                )

    seq_elo, history = sequential_anchor_elo(records, initial_elo=args.initial_elo, k_factor=args.k_factor)
    mle_elo = solve_anchor_mle_elo(records, initial_elo=args.initial_elo)
    tier_stats = summarize_by_tier(records)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "timestamp_utc",
            "tier",
            "opponent_key",
            "opponent_name",
            "anchor_elo",
            "carnage_team",
            "carnage_goals",
            "opponent_goals",
            "outcome",
            "seq_elo_before",
            "seq_elo_after",
        ])
        now = datetime.now(timezone.utc).isoformat()
        for rec, before, after in history:
            writer.writerow([
                now,
                rec.tier,
                rec.opponent_key,
                rec.opponent_name,
                f"{rec.anchor_elo:.1f}",
                rec.carnage_team,
                rec.carnage_goals,
                rec.opponent_goals,
                f"{rec.outcome:.1f}",
                f"{before:.2f}",
                f"{after:.2f}",
            ])

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "games_played": len(records),
        "sequential_anchor_elo": round(seq_elo, 2),
        "mle_anchor_elo": round(mle_elo, 2),
        "tier_breakdown": tier_stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] games={len(records)} | seq_elo={seq_elo:.1f} | mle_elo={mle_elo:.1f}")
    print(f"[saved] {csv_path} and {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Carnage-Lite 1v1 ELO against RLBot v5 BotPack opponents.")
    parser.add_argument("--policy", type=Path, default=REPO_ROOT / "rlgym_play" / "policy.pt", help="policy.pt, POLICY.lt, or checkpoint directory")
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER_PATH, help="Opponent roster TOML path")
    parser.add_argument("--carnage-toml", type=Path, default=DEFAULT_CARNAGE_TOML, help="Carnage bot.toml path")
    parser.add_argument("--botpack-dir", type=Path, default=None, help="Local RLBot v5 BotPack directory")
    parser.add_argument("--server-path", type=Path, default=None, help="Optional explicit path to RLBotServer.exe")
    parser.add_argument("--tiers", nargs="*", default=None, help="Filter tiers (silver gold platinum diamond grand_champ ssl)")
    parser.add_argument("--opponents", nargs="*", default=None, help="Filter opponent keys or display names")
    parser.add_argument("--include-non-1v1-tagged", action="store_true", help="Include bots lacking a '1v1' tag in bot.toml (Noob Black, Willo 24k)")
    parser.add_argument("--games-per-opponent", type=int, default=2, help="Games per opponent (alternating Blue/Orange teams)")
    parser.add_argument("--initial-elo", type=float, default=800.0, help="Starting Elo for sequential updates")
    parser.add_argument("--k-factor", type=float, default=32.0, help="Elo K-factor for sequential updates")
    parser.add_argument("--launcher", choices=["Steam", "Epic", "Custom", "NoLaunch"], default="Epic")
    parser.add_argument("--launcher-arg", default="", help="Extra launcher arg (e.g. 'legendary' for Custom)")
    parser.add_argument("--map-upk", default="Stadium_P")
    parser.add_argument("--skip-replays", action="store_true", default=True)
    parser.add_argument("--instant-start", action="store_true", default=True)
    parser.add_argument("--max-match-seconds", type=float, default=600.0)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Validate policy, observation/action parity, and BotPack paths without launching Rocket League")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.games_per_opponent <= 0:
        parser.error("--games-per-opponent must be positive")
    all_opponents = load_roster(args.roster)
    opponents = filter_opponents(all_opponents, args.tiers, args.opponents, args.include_non_1v1_tagged)
    if args.dry_run:
        return run_dry_run(args.policy, opponents, args.botpack_dir, args.games_per_opponent)
    return run_rlbot_gauntlet(args, opponents)


if __name__ == "__main__":
    raise SystemExit(main())
