from __future__ import annotations

import math
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BotOpponent:
    key: str
    name: str
    tier: str
    agent_id: str
    repo: str
    bot_toml: str
    anchor_elo: float
    supports_1v1_tag: bool = True
    notes: str = ""


@dataclass(frozen=True)
class MatchRecord:
    opponent_key: str
    opponent_name: str
    tier: str
    anchor_elo: float
    carnage_team: int
    carnage_goals: int
    opponent_goals: int

    @property
    def outcome(self) -> float:
        if self.carnage_goals > self.opponent_goals:
            return 1.0
        if self.carnage_goals < self.opponent_goals:
            return 0.0
        return 0.5


def expected_win_prob(rating_a: float, rating_b: float) -> float:
    """Standard logistic Elo expectation on scale 400."""
    diff = max(-2000.0, min(2000.0, rating_b - rating_a))
    return 1.0 / (1.0 + math.pow(10.0, diff / 400.0))


def sequential_anchor_elo(
    matches: Iterable[MatchRecord],
    initial_elo: float = 800.0,
    k_factor: float = 32.0,
) -> tuple[float, list[tuple[MatchRecord, float, float]]]:
    """Update Carnage's Elo sequentially against fixed opponent anchor ratings."""
    rating = float(initial_elo)
    history: list[tuple[MatchRecord, float, float]] = []
    for match in matches:
        before = rating
        exp = expected_win_prob(before, match.anchor_elo)
        rating = before + k_factor * (match.outcome - exp)
        history.append((match, before, rating))
    return rating, history


def solve_anchor_mle_elo(
    matches: Iterable[MatchRecord],
    initial_elo: float = 800.0,
    max_iter: int = 80,
) -> float:
    """
    Order-independent MLE Elo estimate against fixed opponent anchor ratings.
    Returns initial_elo when there are no matches, and clamps extreme all-win /
    all-loss runs cleanly to +/- 400 around the extreme played anchor.
    """
    records = list(matches)
    if not records:
        return float(initial_elo)

    wins = sum(r.outcome for r in records)
    if wins == 0.0:
        return min(r.anchor_elo for r in records) - 400.0
    if wins == len(records):
        return max(r.anchor_elo for r in records) + 400.0

    low = min(r.anchor_elo for r in records) - 600.0
    high = max(r.anchor_elo for r in records) + 600.0
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        expected_total = sum(expected_win_prob(mid, r.anchor_elo) for r in records)
        if expected_total < wins:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def load_roster(roster_path: Path) -> list[BotOpponent]:
    """Parse rlbot_v5/roster.toml into an ordered list of BotOpponent definitions."""
    data = tomllib.loads(Path(roster_path).read_text(encoding="utf-8"))
    tier_anchors: dict[str, float] = {
        str(k): float(v) for k, v in data.get("tier_anchors", {}).items()
    }
    opponents: list[BotOpponent] = []
    for row in data.get("opponents", []):
        tier = str(row["tier"])
        anchor = float(row.get("anchor_elo", tier_anchors.get(tier, 800.0)))
        opponents.append(
            BotOpponent(
                key=str(row["key"]),
                name=str(row["name"]),
                tier=tier,
                agent_id=str(row["agent_id"]),
                repo=str(row["repo"]),
                bot_toml=str(row["bot_toml"]),
                anchor_elo=anchor,
                supports_1v1_tag=bool(row.get("supports_1v1_tag", True)),
                notes=str(row.get("notes", "")),
            )
        )
    return opponents


def elo_to_1v1_rank(elo: float) -> str:
    """Map a Rocket League 1v1 ELO/MMR value to its standard Ranked Duel rank tier."""
    thresholds = (
        (115.0, "Bronze 1"),
        (175.0, "Bronze 2"),
        (235.0, "Bronze 3"),
        (295.0, "Silver 1"),
        (355.0, "Silver 2"),
        (415.0, "Silver 3"),
        (475.0, "Gold 1"),
        (555.0, "Gold 2"),
        (635.0, "Gold 3"),
        (695.0, "Platinum 1"),
        (755.0, "Platinum 2"),
        (815.0, "Platinum 3"),
        (875.0, "Diamond 1"),
        (935.0, "Diamond 2"),
        (995.0, "Diamond 3"),
        (1055.0, "Champion 1"),
        (1095.0, "Champion 2"),
        (1175.0, "Champion 3"),
        (1230.0, "Grand Champion 1"),
        (1290.0, "Grand Champion 2"),
        (1342.0, "Grand Champion 3"),
    )
    value = float(elo)
    for cutoff, rank_name in thresholds:
        if value < cutoff:
            return rank_name
    return "Supersonic Legend"


def summarize_by_tier(matches: Iterable[MatchRecord]) -> dict[str, dict[str, float | int]]:
    """Aggregate W/D/L and goal diff per opponent tier."""
    summary: dict[str, dict[str, float | int]] = {}
    for m in matches:
        bucket = summary.setdefault(
            m.tier,
            {"games": 0, "wins": 0, "draws": 0, "losses": 0, "goals_for": 0, "goals_against": 0},
        )
        bucket["games"] += 1
        bucket["goals_for"] += m.carnage_goals
        bucket["goals_against"] += m.opponent_goals
        if m.outcome == 1.0:
            bucket["wins"] += 1
        elif m.outcome == 0.0:
            bucket["losses"] += 1
        else:
            bucket["draws"] += 1
    for bucket in summary.values():
        games = max(1, int(bucket["games"]))
        bucket["win_rate"] = (int(bucket["wins"]) + 0.5 * int(bucket["draws"])) / games
    return summary
