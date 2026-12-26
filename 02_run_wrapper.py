import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
import numpy as np
import pandas as pd
from runtime_utils import RunTimer, resolve_device, save_runtime_log


ADAPTER_SPECS: dict[str, dict[str, str]] = {
    "grnformer": {
        "repo_env": "GRNFORMER_REPO",
        "default_repo": "data/raw/GRNformer",
        "cmd": (
            '"{python}" infer_grn.py '
            '--exp_file "{expr}" --tf_file "{tfs}" --output_file "{raw_out}" '
            '--ckpt_path "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt" '
            "--coexpression_threshold 0.1 --max_subgraph_size 100"
        ),
        "notes": "Verified against BioinfoMachineLearning/GRNformer infer_grn.py --help.",
    },

    "hyperg_vae": {
        "repo_env": "HYPERG_VAE_REPO",
        "default_repo": "data/raw/HyperG-VAE",
        "cmd": (
            '"{python}" main.py --task non_celltype_GRN '
            '--dataset_name hyperg_run --data_file "{expr}" '
            '--net_file "{tfs}" --n_epochs 2'
        ),
        "raw_output_rel": "hyperg_run/GRN_inference_link.tsv",
        "notes": "Verified on mESC_100 CPU; raise --n_epochs via --cmd-template on lab GPU.",
    },

    "grlgrn": {
        "repo_env": "GRLGRN_REPO",
        "default_repo": "data/raw/GRLGRN",
        "cmd": "{python} run_grlgrn.py --expr {expr} --tfs {tfs} --out {raw_out}",
        "notes": "Override command via --cmd-template after checking cloned GRLGRN entry script.",
    },
    "gt_grn": {
        "repo_env": "GT_GRN_REPO",
        "default_repo": "data/raw/GT-GRN",
        "cmd": "{python} main.py --expr {expr} --tfs {tfs} --out {raw_out}",
        "notes": "Override command via --cmd-template after checking cloned GT-GRN entry script.",
    },
    "granger": {
        "repo_env": "GRANGER_REPO",
        "default_repo": "data/raw/GRANGER",
        "cmd": "{python} main.py --expr {expr} --tfs {tfs} --out {raw_out}",
        "notes": "Override command via --cmd-template after checking cloned GRANGER entry script.",
    },
    "ftgrn": {
        "repo_env": "FTGRN_REPO",
        "default_repo": "data/raw/FTGRN",
        "cmd": "{python} infer.py --expr {expr} --tfs {tfs} --out {raw_out}",
        "notes": "Override command via --cmd-template after checking cloned FTGRN entry script.",
    },
}


def run_pearson_baseline(
    expr_csv: Path,
    tfs_csv: Path | None = None,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Fast CPU/GPU sanity baseline using |Pearson r| on arcsinh-normalized counts."""
    expr = pd.read_csv(expr_csv, index_col=0)
    expr.index = expr.index.astype(str).str.strip()
    genes = expr.index.tolist()
    values = np.arcsinh(expr.to_numpy(dtype=np.float32))
    corr = np.abs(np.corrcoef(values))
    np.nan_to_num(corr, copy=False, nan=0.0)
    np.fill_diagonal(corr, 0.0)

    if tfs_csv and tfs_csv.exists():
        tf_set = set(pd.read_csv(tfs_csv).iloc[:, 0].astype(str).str.strip())
        src_indices = [i for i, g in enumerate(genes) if g in tf_set]
    else:
        src_indices = list(range(len(genes)))

    rows = [
        {"source": genes[i], "target": genes[j], "score": float(corr[i, j])}
        for i in src_indices
        for j in range(len(genes))
        if i != j and corr[i, j] >= threshold
    ]
    return pd.DataFrame(rows, columns=["source", "target", "score"])


def normalize_predictions(
    raw_path: Path,
    tfs_csv: Path | None = None,
) -> pd.DataFrame:
    """Convert either edge-list CSV/TSV or square gene x gene matrix to source,target,score."""
    sep = "\t" if raw_path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(raw_path, sep=sep)
    cols = {c.lower().strip(): c for c in df.columns}

    has_edge_cols = any(k in cols for k in ("source", "tf", "gene1")) and any(
        k in cols for k in ("target", "gene2")
    )
    if has_edge_cols:
        src_col = cols.get("source") or cols.get("tf") or cols.get("gene1") or df.columns[0]
        dst_col = cols.get("target") or cols.get("gene2") or df.columns[1]
        score_col = (
            cols.get("score")
            or cols.get("weight")
            or cols.get("prob")
            or cols.get("edgeweight")
            or df.columns[2]
        )
        out = pd.DataFrame(
            {
                "source": df[src_col].astype(str).str.strip(),
                "target": df[dst_col].astype(str).str.strip(),
                "score": pd.to_numeric(df[score_col], errors="coerce").fillna(0.0).abs(),
            }
        )
    else:
        mat = pd.read_csv(raw_path, sep=sep, index_col=0)
        mat.index = mat.index.astype(str).str.strip()
        mat.columns = mat.columns.astype(str).str.strip()
        stacked = mat.stack().reset_index()
        stacked.columns = ["source", "target", "score"]
        stacked["score"] = pd.to_numeric(stacked["score"], errors="coerce").fillna(0.0)
        out = stacked

    out = out[out["source"] != out["target"]]
    if tfs_csv and tfs_csv.exists():
        tf_set = set(pd.read_csv(tfs_csv).iloc[:, 0].astype(str).str.strip())
        out = out[out["source"].isin(tf_set)]
    out = out.sort_values("score", ascending=False).drop_duplicates(["source", "target"])
    return out.reset_index(drop=True)


def run_subprocess_with_vram(
    cmd: list[str],
    cwd: Path,
    track_gpu: bool,
) -> tuple[float, float]:
    """Run an external model command and sample peak GPU memory via nvidia-smi."""
    peak_mb = 0.0
    stop_event = threading.Event()

    def poll_nvidia_smi() -> None:
        nonlocal peak_mb
        while not stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
                if vals:
                    peak_mb = max(peak_mb, max(vals))
            except (OSError, subprocess.SubprocessError, ValueError):
                return
            time.sleep(0.2)

    poller = threading.Thread(target=poll_nvidia_smi, daemon=True) if track_gpu else None
    t0 = time.perf_counter()
    if poller:
        poller.start()
    try:
        subprocess.run(cmd, cwd=str(cwd), check=True)
    finally:
        elapsed = time.perf_counter() - t0
        stop_event.set()
        if poller:
            poller.join(timeout=1.0)
    return elapsed, round(peak_mb, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified GRN benchmark runner.")
    parser.add_argument(
        "--method",
        default="pearson_baseline",
        choices=["pearson_baseline", *ADAPTER_SPECS.keys()],
    )
    parser.add_argument("--dataset", default="mESC_tiny")
    parser.add_argument("--expr", type=Path, default=None)
    parser.add_argument("--tfs", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--model-python", default="python")
    parser.add_argument("--cmd-template", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-adapters", action="store_true")
    args = parser.parse_args()

    if args.list_adapters:
        print(json.dumps(ADAPTER_SPECS, indent=2))
        return
    if not (args.expr and args.out_dir):
        parser.error("--expr and --out-dir are required unless --list-adapters is set.")

    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.method == "pearson_baseline":
        with RunTimer(device) as timer:
            preds = run_pearson_baseline(args.expr, args.tfs)
        wall_seconds, peak_vram_mb = timer.wall_seconds, timer.peak_vram_mb
    else:
        spec = ADAPTER_SPECS[args.method]
        repo_dir = args.repo_dir or Path(os.environ.get(spec["repo_env"], spec["default_repo"]))
        raw_out = (args.out_dir / "raw_output.csv").resolve()
        template = args.cmd_template or spec["cmd"]
        formatted = template.format(
            python=args.model_python,
            expr=str(args.expr.resolve()),
            tfs=str(args.tfs.resolve()) if args.tfs else "",
            raw_out=str(raw_out),
        )
        cmd = shlex.split(formatted, posix=(os.name != "nt"))
        cmd = [tok.strip('"').strip("'") for tok in cmd if tok.strip('"').strip("'")]

        if args.dry_run:
            print(json.dumps({"method": args.method, "cwd": str(repo_dir), "cmd": cmd}, indent=2))
            return
        wall_seconds, peak_vram_mb = run_subprocess_with_vram(
            cmd=cmd,
            cwd=repo_dir,
            track_gpu=(device.type == "cuda"),
        )
        preds = normalize_predictions(raw_out, args.tfs)

    preds.to_csv(args.out_dir / "predictions.csv", index=False)
    runtime = save_runtime_log(
        out_dir=args.out_dir,
        method=args.method,
        dataset=args.dataset,
        device=device,
        wall_seconds=wall_seconds,
        peak_vram_mb=peak_vram_mb,
    )
    print(json.dumps({**runtime, "n_predictions": len(preds)}, indent=2))


if __name__ == "__main__":
    main()
