"""Launch the four consecutive PPO runs with the original hyperparameters."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Save targets, initial learning rate, entropy coefficient, target KL, evaluation episodes
STAGES = [
    ((100_000, 250_000, 500_000), 2.5e-4, 0.01, 0.03, 10),
    ((750_000, 1_000_000), 1.5e-4, 0.005, 0.03, 20),
    ((1_200_000, 1_400_000, 1_600_000), 5e-5, 0.001, 0.015, 20),
    ((1_800_000, 2_000_000, 2_200_000), 2e-5, 0.0002, 0.01, 20),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--through", choices=range(1, 5), type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without training.")
    args = parser.parse_args()
    root = args.output_dir / "preview"
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="stages_", dir=args.output_dir))
    previous = None
    for idx, (targets, rate, entropy, kl, episodes) in enumerate(STAGES[:args.through], 1):
        folder = root / f"stage{idx}"
        cmd = [
            sys.executable, str(Path(__file__).with_name("train.py")),
            "--device", args.device, "--total-steps", str(targets[-1]),
            "--save-at", *map(str, targets), "--learning-rate", str(rate),
            "--entropy-coef", str(entropy), "--target-kl", str(kl),
            "--eval-episodes", str(episodes), "--output-dir", str(folder),
        ]
        if previous is not None:
            cmd.extend(["--resume", str(previous)])
        print(subprocess.list2cmdline(cmd), flush=True)
        filename = f"step_{targets[-1]}.pt"
        if args.dry_run:
            previous = folder / "<timestamp>" / filename
        else:
            subprocess.run(cmd, check=True)
            previous, = folder.glob(f"*/{filename}")


if __name__ == "__main__":
    main()
