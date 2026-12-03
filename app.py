"""Run the simulated Edge-Fog-Cloud benchmark and print the ranked decision matrix."""

import argparse
import logging

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.benchmark_simulator import run_empirical_benchmark


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=100, help="frames simulated per tier (default 100)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible output (default 42)")
    p.add_argument("--out", default="results", help="output directory for CSV files")
    args = p.parse_args()
    if args.frames <= 0:
        p.error("--frames must be > 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    df = run_empirical_benchmark(num_frames=args.frames, output_dir=args.out, seed=args.seed)
    cols = ["tier", "mean_rtt_ms", "p95_rtt_ms", "p99_rtt_ms", "loss_rate", "system_cost_unit", "accuracy_score", "decision_score"]
    print("\nSIMULATED Edge/Fog/Cloud benchmark (parameters are assumptions, not measurements)\n")
    print(df[cols].to_string(index=False))
    print(f"\nBest tier under current weights: {df.iloc[0]['tier']} (score {df.iloc[0]['decision_score']:.3f})")
    print(f"CSV files written to: {args.out}/")


if __name__ == "__main__":
    main()
