from __future__ import annotations

import argparse
import atexit
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlbot_v5.elo_math import (
    BotOpponent,
    MatchRecord,
    elo_to_1v1_rank,
    load_roster,
    solve_anchor_mle_elo,
    summarize_by_tier,
)
from rlbot_v5.eval_elo import filter_opponents, index_botpack_by_agent_id, resolve_opponent_toml

TIER_ORDER: tuple[str, ...] = ("silver", "gold", "platinum", "diamond", "grand_champ", "ssl")
DEFAULT_ROSTER_PATH = Path(__file__).with_name("roster.toml")
DEFAULT_RESULTS_DIR = Path(__file__).with_name("results")


def tier_to_index(tier: str) -> int:
    normalized = tier.strip().lower()
    if normalized in TIER_ORDER:
        return TIER_ORDER.index(normalized) + 1
    return 0


def group_opponents_by_tier(opponents: Sequence[BotOpponent]) -> list[tuple[str, list[BotOpponent]]]:
    grouped: dict[str, list[BotOpponent]] = {}
    for opp in opponents:
        grouped.setdefault(opp.tier.lower(), []).append(opp)
    ordered: list[tuple[str, list[BotOpponent]]] = []
    for tier in TIER_ORDER:
        if tier in grouped:
            ordered.append((tier, grouped[tier]))
    return ordered


def run_progressive_gauntlet(
    tier_groups: Sequence[tuple[str, Sequence[BotOpponent]]],
    play_game_fn: Callable[[BotOpponent, int], tuple[int, int] | None],
    games_per_opponent: int = 2,
    advance_win_rate: float = 0.50,
    initial_elo: float = 450.0,
    play_tier_fn: Callable[[str, Sequence[BotOpponent], int], list[MatchRecord]] | None = None,
) -> dict[str, object]:
    """
    Evaluate Carnage progressively from the lowest tier upward:
    play Silver -> advance to Gold if win_rate >= advance_win_rate (with net non-negative goals on ties)
    -> Platinum -> Diamond -> Grand Champ -> SSL, stopping on the first failed tier.
    """
    all_records: list[MatchRecord] = []
    tier_outcomes: list[dict[str, object]] = []
    highest_cleared = "none"
    frontier_tier = tier_groups[0][0] if tier_groups else "none"

    for tier_name, bots in tier_groups:
        frontier_tier = tier_name
        tier_records: list[MatchRecord] = []
        if play_tier_fn is not None:
            tier_records = play_tier_fn(tier_name, bots, games_per_opponent)
            all_records.extend(tier_records)
        else:
            for opp in bots:
                for game_idx in range(games_per_opponent):
                    carnage_team = game_idx % 2
                    score = play_game_fn(opp, carnage_team)
                    if score is None:
                        break
                    carnage_goals, opp_goals = score
                    rec = MatchRecord(
                        opponent_key=opp.key,
                        opponent_name=opp.name,
                        tier=tier_name,
                        anchor_elo=opp.anchor_elo,
                        carnage_team=carnage_team,
                        carnage_goals=carnage_goals,
                        opponent_goals=opp_goals,
                    )
                    tier_records.append(rec)
                    all_records.append(rec)

        if not tier_records:
            tier_outcomes.append(
                {
                    "tier": tier_name,
                    "games": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "goals_for": 0,
                    "goals_against": 0,
                    "win_rate": 0.0,
                    "passed": False,
                }
            )
            break

        tier_stats = summarize_by_tier(tier_records).get(tier_name, {})
        win_rate = float(tier_stats.get("win_rate", 0.0))
        goals_for = int(tier_stats.get("goals_for", 0))
        goals_against = int(tier_stats.get("goals_against", 0))
        passed = (win_rate > advance_win_rate) or (
            abs(win_rate - advance_win_rate) < 1e-6 and goals_for >= goals_against
        )
        tier_outcomes.append(
            {
                "tier": tier_name,
                "games": len(tier_records),
                "wins": int(tier_stats.get("wins", 0)),
                "draws": int(tier_stats.get("draws", 0)),
                "losses": int(tier_stats.get("losses", 0)),
                "goals_for": goals_for,
                "goals_against": goals_against,
                "win_rate": round(win_rate, 4),
                "passed": passed,
            }
        )
        if passed:
            highest_cleared = tier_name
        else:
            break

    elo = solve_anchor_mle_elo(all_records, initial_elo=initial_elo)
    rounded_elo = round(float(elo), 3)
    rank_name = elo_to_1v1_rank(rounded_elo)
    summary_parts = [
        f"{row['tier']}:{'PASS' if row['passed'] else 'FAIL'}({row['wins']}W-{row['losses']}L {row['goals_for']}:{row['goals_against']})"
        for row in tier_outcomes
    ]
    summary_line = (
        f"elo={rounded_elo:.1f} [{rank_name}] cleared={highest_cleared} frontier={frontier_tier} | "
        + ", ".join(summary_parts)
    )
    return {
        "handled": bool(all_records),
        "new_rating": rounded_elo,
        "rank": rank_name,
        "highest_tier_cleared": highest_cleared,
        "highest_tier_index": tier_to_index(highest_cleared),
        "frontier_tier": frontier_tier,
        "frontier_tier_index": tier_to_index(frontier_tier),
        "tier_outcomes": tier_outcomes,
        "records": all_records,
        "summary": summary_line,
    }


def append_tiered_history(
    results_dir: Path,
    timesteps: int,
    eval_result: dict[str, object],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tiered_elo_history.csv"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow([
                "timestamp_utc",
                "total_timesteps",
                "rating",
                "rank",
                "highest_tier_cleared",
                "frontier_tier",
                "summary",
            ])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            timesteps,
            eval_result["new_rating"],
            eval_result.get("rank", ""),
            eval_result["highest_tier_cleared"],
            eval_result["frontier_tier"],
            eval_result["summary"],
        ])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run tiered Silver->SSL 1v1 ELO evaluation for GigaLearnCPP.")
    parser.add_argument("--arena-bin", type=Path, required=True, help="Path to Carnage binary supporting --arena-host")
    parser.add_argument("--meshes", type=Path, default=REPO_ROOT / "collision_meshes")
    parser.add_argument("--policy", type=Path, required=True, help="Folder containing current POLICY.lt")
    parser.add_argument("--botpack-dir", type=Path, required=True, help="Local RLBot v5 BotPack root folder")
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER_PATH)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--games-per-opponent", type=int, default=50)
    parser.add_argument("--match-seconds", type=float, default=300.0)
    parser.add_argument("--parallel-workers", type=int, default=0, help="Concurrent match workers (0 = auto CPU count)")
    parser.add_argument("--advance-win-rate", type=float, default=0.50)
    parser.add_argument("--timesteps", type=int, default=0)
    parser.add_argument("--include-non-1v1-tagged", action="store_true")
    parser.add_argument("--no-csv", action="store_true", help="Skip appending tiered_elo_history.csv (log via W&B instead)")
    return parser


_WORKER_HOST = None


def _close_worker_host() -> None:
    global _WORKER_HOST
    if _WORKER_HOST is not None:
        try:
            _WORKER_HOST.close()
        except Exception:
            pass
        _WORKER_HOST = None


def _init_worker_host(arena_bin_str: str, meshes_str: str, policy_str: str) -> None:
    global _WORKER_HOST
    from rlbot_v5.rocketsim_server import ArenaHostClient

    _WORKER_HOST = ArenaHostClient(Path(arena_bin_str), Path(meshes_str), Path(policy_str))
    atexit.register(_close_worker_host)


def _worker_play_match(task: tuple[BotOpponent, str, int, float]) -> tuple[BotOpponent, int, tuple[int, int] | None]:
    opp, bot_toml_str, carnage_team, match_seconds = task
    assert _WORKER_HOST is not None
    try:
        score = _WORKER_HOST.play_match_with_rlbot_v5(
            Path(bot_toml_str),
            carnage_team=carnage_team,
            match_seconds=match_seconds,
        )
        return opp, carnage_team, score
    except Exception as exc:
        print(f"[TieredELO] Skipping failed opponent {opp.name} ({opp.tier}): {exc}", file=sys.stderr)
        return opp, carnage_team, None


def main(argv: Sequence[str] | None = None) -> int:
    from rlbot_v5.rocketsim_server import ArenaHostClient, is_opponent_launchable

    args = build_parser().parse_args(argv)
    all_opponents = load_roster(args.roster)
    opponents = filter_opponents(
        all_opponents,
        tiers=None,
        names_or_keys=None,
        include_non_1v1_tagged=args.include_non_1v1_tagged,
    )

    idx_map = index_botpack_by_agent_id(args.botpack_dir)
    resolved_paths: dict[str, Path] = {}
    available: list[BotOpponent] = []
    skipped: list[dict[str, str]] = []
    for opp in opponents:
        bot_toml = resolve_opponent_toml(opp, args.botpack_dir, idx_map)
        if bot_toml is None:
            skipped.append({"name": opp.name, "tier": opp.tier, "reason": "bot.toml missing in botpack-dir"})
            continue
        ok, reason = is_opponent_launchable(bot_toml)
        if not ok:
            skipped.append({"name": opp.name, "tier": opp.tier, "reason": reason})
            print(f"[TieredELO] Skipping unlaunchable {opp.name} ({opp.tier}): {reason}", file=sys.stderr)
            continue
        resolved_paths[opp.key] = bot_toml
        available.append(opp)

    tier_groups = group_opponents_by_tier(available)
    if not tier_groups:
        payload = {
            "handled": False,
            "new_rating": 0.0,
            "skipped_opponents": skipped,
            "summary": "No launchable BotPack opponents resolved",
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    max_tier_games = max(len(bots) * args.games_per_opponent for _, bots in tier_groups)
    auto_workers = max(1, min(max_tier_games, os.cpu_count() or 2))
    workers = auto_workers if args.parallel_workers <= 0 else min(max_tier_games, args.parallel_workers)

    if workers <= 1:
        host = ArenaHostClient(args.arena_bin, args.meshes, args.policy)
        try:
            def _play_safe(opp: BotOpponent, team: int) -> tuple[int, int] | None:
                try:
                    return host.play_match_with_rlbot_v5(
                        resolved_paths[opp.key],
                        carnage_team=team,
                        match_seconds=args.match_seconds,
                    )
                except Exception as exc:
                    print(f"[TieredELO] Skipping failed opponent {opp.name} ({opp.tier}): {exc}", file=sys.stderr)
                    return None

            eval_result = run_progressive_gauntlet(
                tier_groups=tier_groups,
                play_game_fn=_play_safe,
                games_per_opponent=args.games_per_opponent,
                advance_win_rate=args.advance_win_rate,
            )
        finally:
            host.close()
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker_host,
            initargs=(str(args.arena_bin), str(args.meshes), str(args.policy)),
        ) as executor:
            def _play_tier_parallel(tier_name: str, bots: Sequence[BotOpponent], games_per_opp: int) -> list[MatchRecord]:
                tasks: list[tuple[BotOpponent, str, int, float]] = [
                    (opp, str(resolved_paths[opp.key]), game_idx % 2, args.match_seconds)
                    for opp in bots
                    for game_idx in range(games_per_opp)
                ]
                futures = [executor.submit(_worker_play_match, task) for task in tasks]
                records: list[MatchRecord] = []
                for fut in as_completed(futures):
                    opp, carnage_team, score = fut.result()
                    if score is None:
                        continue
                    records.append(
                        MatchRecord(
                            opponent_key=opp.key,
                            opponent_name=opp.name,
                            tier=tier_name,
                            anchor_elo=opp.anchor_elo,
                            carnage_team=carnage_team,
                            carnage_goals=score[0],
                            opponent_goals=score[1],
                        )
                    )
                return records

            eval_result = run_progressive_gauntlet(
                tier_groups=tier_groups,
                play_game_fn=lambda _opp, _team: None,
                games_per_opponent=args.games_per_opponent,
                advance_win_rate=args.advance_win_rate,
                play_tier_fn=_play_tier_parallel,
            )

    if not args.no_csv:
        append_tiered_history(args.results_dir, args.timesteps, eval_result)
    serializable = {k: v for k, v in eval_result.items() if k != "records"}
    if skipped:
        serializable["skipped_opponents"] = skipped
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
