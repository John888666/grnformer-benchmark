import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a synthetic expression.csv from a master_test_*.csv split for CPU dry runs."
    )
    parser.add_argument("--split", type=Path, required=True, help="Path to master_test_*.csv")
    parser.add_argument(
        "--clean-pool",
        type=Path,
        default=None,
        help="Optional clean_evaluation_pool_all_pairs_*.csv to include all pool genes",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/tiny_cpu/mESC_500_dryrun"))
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_df = pd.read_csv(args.split)
    cols = {c.lower().strip(): c for c in split_df.columns}
    tf_col = cols.get("tf") or cols.get("source") or split_df.columns[0]
    tgt_col = cols.get("target") or split_df.columns[1]
    lbl_col = cols.get("label")

    tfs = sorted(set(split_df[tf_col].astype(str).str.strip()))
    genes = set(tfs) | set(split_df[tgt_col].astype(str).str.strip())

    if args.clean_pool and args.clean_pool.exists():
        pool_df = pd.read_csv(args.clean_pool)
        pcols = {c.lower().strip(): c for c in pool_df.columns}
        ptf = pcols.get("tf") or pcols.get("source") or pool_df.columns[0]
        ptgt = pcols.get("target") or pool_df.columns[1]
        genes |= set(pool_df[ptf].astype(str).str.strip())
        genes |= set(pool_df[ptgt].astype(str).str.strip())

    gene_list = sorted(genes)
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}

    rng = np.random.default_rng(args.seed)
    expr = rng.lognormal(mean=0.5, sigma=0.8, size=(len(gene_list), args.n_cells)).astype(
        np.float32
    )

    if lbl_col is not None:
        pos_df = split_df[pd.to_numeric(split_df[lbl_col], errors="coerce") == 1]
    else:
        pos_df = split_df
    for s, t in zip(pos_df[tf_col].astype(str).str.strip(), pos_df[tgt_col].astype(str).str.strip()):
        if s in gene_to_idx and t in gene_to_idx and s != t:
            expr[gene_to_idx[t]] += 0.6 * expr[gene_to_idx[s]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = [f"Cell_{i}" for i in range(args.n_cells)]
    pd.DataFrame(expr, index=gene_list, columns=cells).to_csv(args.out_dir / "expression.csv")
    pd.DataFrame({"TF": tfs}).to_csv(args.out_dir / "tfs.csv", index=False)

    summary = {
        "out_dir": str(args.out_dir),
        "n_genes": len(gene_list),
        "n_tfs": len(tfs),
        "n_cells": args.n_cells,
        "n_positive_edges_seeded": len(pos_df),
    }
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
