import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd


def load_gene_list(csv_path: Path | None) -> set[str]:
    """Read gene/TF symbols from the first column of a CSV."""
    if csv_path is None or not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return {g.strip() for g in df.iloc[:, 0].astype(str) if g.strip()}


def load_network(csv_path: Path) -> pd.DataFrame:
    """Load directed (source, target) regulatory edges without self-loops."""
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    src_col = cols.get("source") or cols.get("tf") or cols.get("gene1") or df.columns[0]
    dst_col = cols.get("target") or cols.get("gene2") or df.columns[1]
    out = pd.DataFrame(
        {
            "source": df[src_col].astype(str).str.strip(),
            "target": df[dst_col].astype(str).str.strip(),
        }
    )
    return out[out["source"] != out["target"]].drop_duplicates().reset_index(drop=True)


def slice_mesc_tiny(
    expr_csv: Path,
    network_csv: Path,
    out_dir: Path,
    tfs_csv: Path | None = None,
    n_genes: int = 100,
    n_cells: int = 50,
    n_tfs: int = 8,
    seed: int = 42,
) -> dict[str, int | str]:
    """Slice n_genes (with active TFs) and n_cells from BEELINE mESC."""
    rng = np.random.default_rng(seed)
    expr = pd.read_csv(expr_csv, index_col=0)
    expr.index = expr.index.astype(str).str.strip()
    expr = expr[~expr.index.duplicated(keep="first")]

    gene_set = set(expr.index)
    net = load_network(network_csv)
    net = net[net["source"].isin(gene_set) & net["target"].isin(gene_set)]

    tf_candidates = load_gene_list(tfs_csv)
    if tf_candidates:
        net = net[net["source"].isin(tf_candidates)]

    tf_counts = net["source"].value_counts()
    if tf_counts.empty:
        raise ValueError("No overlapping TF-target edges found between expression and network.")

    selected_tfs = tf_counts.head(min(n_tfs, len(tf_counts))).index.tolist()
    active_net = net[net["source"].isin(selected_tfs)]

    variances = expr.var(axis=1)
    target_order = (
        variances.loc[sorted(set(active_net["target"]) - set(selected_tfs))]
        .sort_values(ascending=False)
        .index.tolist()
    )
    remaining_order = (
        variances.drop(labels=selected_tfs + target_order, errors="ignore")
        .sort_values(ascending=False)
        .index.tolist()
    )

    keep_targets = min(len(target_order), max(0, (n_genes - len(selected_tfs)) // 2))
    chosen_genes = list(selected_tfs) + target_order[:keep_targets]
    for g in remaining_order + target_order[keep_targets:]:
        if len(chosen_genes) >= n_genes:
            break
        if g not in chosen_genes:
            chosen_genes.append(g)

    chosen_set = set(chosen_genes)
    sub_net = active_net[active_net["target"].isin(chosen_set)].copy()

    cell_cols = expr.columns.tolist()
    if len(cell_cols) > n_cells:
        pick_idx = np.sort(rng.choice(len(cell_cols), size=n_cells, replace=False))
        chosen_cells = [cell_cols[i] for i in pick_idx]
    else:
        chosen_cells = cell_cols

    sub_expr = expr.loc[chosen_genes, chosen_cells]

    out_dir.mkdir(parents=True, exist_ok=True)
    sub_expr.to_csv(out_dir / "expression.csv")
    pd.DataFrame({"gene": chosen_genes}).to_csv(out_dir / "genes.csv", index=False)
    pd.DataFrame({"tf": selected_tfs}).to_csv(out_dir / "tfs.csv", index=False)
    sub_net.to_csv(out_dir / "test_pos.csv", index=False)

    summary: dict[str, int | str] = {
        "out_dir": str(out_dir),
        "n_genes": len(chosen_genes),
        "n_cells": len(chosen_cells),
        "n_tfs": len(selected_tfs),
        "n_test_positives": len(sub_net),
    }
    (out_dir / "slice_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_selftest() -> None:
    rng = np.random.default_rng(11)
    genes = [f"G{i}" for i in range(250)]
    cells = [f"Cell_{j}" for j in range(120)]
    data = rng.lognormal(mean=0.4, sigma=0.9, size=(len(genes), len(cells)))
    edges = [
        {"Gene1": genes[tf], "Gene2": genes[10 + k]}
        for tf in range(8)
        for k in range(12)
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        expr_path = tmp_dir / "ExpressionData.csv"
        net_path = tmp_dir / "mESC-Chip-seq-network.csv"
        tf_path = tmp_dir / "TFs.csv"
        pd.DataFrame(data, index=genes, columns=cells).to_csv(expr_path)
        pd.DataFrame(edges).to_csv(net_path, index=False)
        pd.DataFrame({"TF": genes[:8]}).to_csv(tf_path, index=False)

        summary = slice_mesc_tiny(
            expr_csv=expr_path,
            network_csv=net_path,
            tfs_csv=tf_path,
            out_dir=tmp_dir / "tiny_out",
        )
        print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Slice a 100-gene, 50-cell CPU test set from BEELINE mESC."
    )
    parser.add_argument("--selftest", action="store_true", help="Run synthetic check.")
    parser.add_argument("--expr", type=Path, help="BEELINE ExpressionData.csv path.")
    parser.add_argument("--network", type=Path, help="Ground-truth network CSV path.")
    parser.add_argument("--tfs", type=Path, default=None, help="Optional TFs.csv path.")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/tiny_cpu/mESC"), help="Output folder."
    )
    parser.add_argument("--n-genes", type=int, default=100)
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--n-tfs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    if not (args.expr and args.network):
        parser.error("--expr and --network are required unless --selftest is set.")

    summary = slice_mesc_tiny(
        expr_csv=args.expr,
        network_csv=args.network,
        tfs_csv=args.tfs,
        out_dir=args.out_dir,
        n_genes=args.n_genes,
        n_cells=args.n_cells,
        n_tfs=args.n_tfs,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
