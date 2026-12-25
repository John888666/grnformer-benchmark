import argparse
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd

def run_step(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multiple GRN methods, evaluate each, and export summary_results.csv."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["pearson_baseline"],
        help="Methods registered in 02_run_wrapper.py",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--expr", type=Path, required=True)
    parser.add_argument("--tfs", type=Path, default=None)
    parser.add_argument("--test-pos", type=Path, required=True)
    parser.add_argument("--clean-neg-pool", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--bootstraps", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--out-root", type=Path, default=Path("results/sweep"))
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    py = sys.executable

    for method in args.methods:
        run_dir = args.out_root / args.dataset / method
        run_dir.mkdir(parents=True, exist_ok=True)

        wrap_cmd = [
            py,
            "02_run_wrapper.py",
            "--method",
            method,
            "--dataset",
            args.dataset,
            "--expr",
            str(args.expr),
            "--device",
            args.device,
            "--out-dir",
            str(run_dir),
        ]
        if args.tfs:
            wrap_cmd.extend(["--tfs", str(args.tfs)])
        run_step(wrap_cmd)

        eval_json = run_dir / "eval.json"
        eval_cmd = [
            py,
            "03_evaluate.py",
            "--predictions",
            str(run_dir / "predictions.csv"),
            "--test-pos",
            str(args.test_pos),
            "--clean-neg-pool",
            str(args.clean_neg_pool),
            "--bootstraps",
            str(args.bootstraps),
            "--threshold",
            str(args.threshold),
            "--out",
            str(eval_json),
        ]
        run_step(eval_cmd)

        runtime = json.loads((run_dir / "metrics_runtime.json").read_text(encoding="utf-8"))
        metrics = json.loads(eval_json.read_text(encoding="utf-8"))
        rows.append({**runtime, **metrics})

    summary_path = args.out_root / args.dataset / "summary_results.csv"
    df = pd.DataFrame(rows)
    df.to_csv(summary_path, index=False)
    print(f"\nSaved combined table to: {summary_path}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
