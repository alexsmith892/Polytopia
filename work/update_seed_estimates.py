"""Build an atomic per-seed probability table from completed campaign journals."""

import argparse
import csv
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


OUTCOMES = ("seat_1_win", "seat_2_win", "draw")


def load_maps(campaign: Path) -> dict[str, dict]:
    maps = {}
    for path in campaign.glob("shards/*/maps/*/metadata.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        maps[metadata["ordered_map_id"]] = metadata
    return maps


def load_completed_games(campaign: Path) -> dict[tuple[str, int], dict]:
    games = {}
    for path in campaign.glob("shards/*/games.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("status") == "completed":
                games[(row["ordered_map_id"], row["replicate_id"])] = row
    return games


def build_rows(campaign: Path, expected_games: int) -> list[dict]:
    maps = load_maps(campaign)
    games = load_completed_games(campaign)
    by_map: dict[str, list[dict]] = {}
    for (ordered_map_id, _), row in games.items():
        by_map.setdefault(ordered_map_id, []).append(row)

    estimates = []
    for ordered_map_id, rows in by_map.items():
        if len(rows) != expected_games or ordered_map_id not in maps:
            continue
        counts = Counter(row["outcome"] for row in rows)
        if any(outcome not in OUTCOMES for outcome in counts):
            continue
        metadata = maps[ordered_map_id]
        n = len(rows)
        denominator = n + len(OUTCOMES)
        estimates.append(
            {
                "generator_seed": metadata["generator_seed"],
                "ordered_map_id": ordered_map_id,
                "layout_family_id": metadata["layout_family_id"],
                "games": n,
                "seat_1_wins": counts["seat_1_win"],
                "seat_2_wins": counts["seat_2_win"],
                "draws": counts["draw"],
                "p_seat_1_win": counts["seat_1_win"] / n,
                "p_seat_2_win": counts["seat_2_win"] / n,
                "p_draw": counts["draw"] / n,
                "seat_balance": (counts["seat_1_win"] - counts["seat_2_win"]) / n,
                "posterior_mean_seat_1_win": (counts["seat_1_win"] + 1) / denominator,
                "posterior_mean_seat_2_win": (counts["seat_2_win"] + 1) / denominator,
                "posterior_mean_draw": (counts["draw"] + 1) / denominator,
                "posterior_mean_seat_balance": (
                    counts["seat_1_win"] - counts["seat_2_win"]
                )
                / denominator,
            }
        )
    return sorted(estimates, key=lambda row: row["generator_seed"])


def atomic_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "generator_seed",
        "ordered_map_id",
        "layout_family_id",
        "games",
        "seat_1_wins",
        "seat_2_wins",
        "draws",
        "p_seat_1_win",
        "p_seat_2_win",
        "p_draw",
        "seat_balance",
        "posterior_mean_seat_1_win",
        "posterior_mean_seat_2_win",
        "posterior_mean_draw",
        "posterior_mean_seat_balance",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--expected-games", type=int, default=30)
    args = parser.parse_args()

    campaign = args.campaign.resolve()
    rows = build_rows(campaign, args.expected_games)
    atomic_csv(campaign / "seed-estimates.csv", rows)
    atomic_json(
        campaign / "seed-estimates-summary.json",
        {
            "schema": "polytopia-seed-estimates-v1",
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "expected_games_per_seed": args.expected_games,
            "completed_seeds": len(rows),
            "completed_games": sum(row["games"] for row in rows),
            "first_seed": rows[0]["generator_seed"] if rows else None,
            "last_seed": rows[-1]["generator_seed"] if rows else None,
            "estimator": {
                "empirical": "outcome_count / games",
                "posterior_mean": "Dirichlet(1,1,1) posterior mean",
                "seat_balance": "P(seat_1_win) - P(seat_2_win)",
            },
        },
    )


if __name__ == "__main__":
    main()
