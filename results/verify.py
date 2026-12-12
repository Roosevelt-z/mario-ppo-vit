"""Check the recorded counts and paired seeds using only the standard library."""

import csv
from pathlib import Path


def read(name, **filters):
    path = Path(__file__).with_name(name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [row for row in csv.DictReader(file)
                if all(row[key] == str(value) for key, value in filters.items())]


def check(rows, label, start, size, expected, key="seed"):
    seeds = [int(row[key]) for row in rows]
    if sorted(seeds) != list(range(start, start + size)):
        raise ValueError(f"{label}: missing, unexpected or repeated seed")
    wins = sum(int(row["cleared"]) for row in rows)
    print(f"{label}: {wins}/{size}")
    if wins != expected:
        raise ValueError(f"Expected {expected} wins for {label}")
    return rows


def main():
    pooled = check(read("holdout", steps=1600000), "1.6M holdout", 30000, 40, 39)
    check(read("holdout", steps=2200000), "2.2M holdout", 30000, 40, 38)
    for level in ("1-1", "1-2", "1-3", "2-1"):
        for policy in ("ppo", "random"):
            original = level == "1-1" and policy == "ppo"
            group = check(read("transfer", level=level, policy=policy),
                          f"{level} {policy}", 41000, 20, 15 if original else 0)
            if original:
                pooled.extend(group)
    for split, start, wins in [("comparison", 52000, {1.0: 49, 0.5: 60, 0.25: 50}),
                               ("fresh", 63000, {1.0: 53, 0.5: 60})]:
        for temperature, expected in wins.items():
            group = read("temperature", split=split, temperature=temperature, env_seed=42)
            check(group, f"{split} T={temperature}", start, 60, expected, "action_seed")
            if temperature == 1.0:
                pooled.extend(group)
    total = sum(int(row["cleared"]) for row in pooled)
    print(f"1-1 pooled T=1: {total}/{len(pooled)} ({total / len(pooled):.1%})")
    failures = {(row["temperature"], row["action_seed"]) for row in
                read("temperature", split="comparison", cleared=0)}
    replay = read("failure_replay")
    matched = {(row["temperature"], row["seed"]) for row in replay if row["matched"] == "1"}
    if failures != matched or len(failures) != len(replay):
        raise ValueError("Replay keys do not match all comparison failures")
    print(f"Matched failure replays: {len(matched)}")


if __name__ == "__main__":
    main()
