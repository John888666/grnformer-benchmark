import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def load_edge_set(
    csv_path: Path | None,
    only_positive: bool = False,
) -> set[tuple[str, str]]:
    """Read directed (TF/source, Target) pairs, filtering Label == 1 if present."""
    if csv_path is None or not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    if only_positive and "label" in cols:
        df = df[pd.to_numeric(df[cols["label"]], errors="coerce") == 1]
    src_col = cols.get("tf") or cols.get("source") or cols.get("gene1") or df.columns[0]
    dst_col = cols.get("target") or cols.get("gene2") or df.columns[1]
    edges: set[tuple[str, str]] = set()
    for s, t in zip(df[src_col].astype(str).str.strip(), df[dst_col].astype(str).str.strip()):
        if s != t:
            edges.add((s, t))
    return edges


def build_clean_negative_pool(
    genes: list[str],
    tfs: list[str],
    test_positives: set[tuple[str, str]],
    train_val_positives: set[tuple[str, str]],
    train_val_negatives: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Fallback pool when --clean-neg-pool is not supplied."""
    excluded = test_positives | train_val_positives | train_val_negatives
    candidate_sources = tfs if tfs else genes
    return [
        (s, t)
        for s in candidate_sources
        for t in genes
        if s != t and (s, t) not in excluded
    ]


def load_prediction_scores(pred_csv: Path) -> dict[tuple[str, str], float]:
    """Load predicted edge scores from a source/TF,target,score CSV."""
    df = pd.read_csv(pred_csv)
    cols = {c.lower().strip(): c for c in df.columns}
    src_col = cols.get("source") or cols.get("tf") or df.columns[0]
    dst_col = cols.get("target") or df.columns[1]
    score_col = cols.get("score") or df.columns[2]
    scores: dict[tuple[str, str], float] = {}
    for s, t, sc in zip(
        df[src_col].astype(str).str.strip(),
        df[dst_col].astype(str).str.strip(),
        df[score_col].astype(float),
    ):
        if s != t:
            pair = (s, t)
            if pair not in scores or sc > scores[pair]:
                scores[pair] = sc
    return scores


def compute_epr(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    k: int | None = None,
) -> float:
    """Early Precision Ratio: precision@k divided by random baseline density."""
    n_pos = len(pos_scores)
    n_total = n_pos + len(neg_scores)
    if n_pos == 0 or n_total == 0:
        return float("nan")
    cutoff = n_pos if k is None else min(k, n_total)
    all_scores = np.concatenate([pos_scores, neg_scores])
    all_labels = np.concatenate(
        [np.ones(n_pos, dtype=np.int32), np.zeros(len(neg_scores), dtype=np.int32)]
    )
    order = np.argsort(-all_scores, kind="mergesort")
    ep_k = float(all_labels[order[:cutoff]].mean())
    baseline_density = n_pos / n_total
    return ep_k / baseline_density if baseline_density > 0 else float("nan")


def evaluate_predictions(
    test_positives: set[tuple[str, str]],
    pred_scores: dict[tuple[str, str], float],
    clean_negatives: list[tuple[str, str]],
    n_bootstraps: int = 100,
    threshold: float = 0.3,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute 100-bootstrap sampled metrics, full-matrix AUROC/AUPRC, and EPR."""
    pos_list = sorted(test_positives)
    if not pos_list:
        raise ValueError("test_positives is empty; cannot compute AUROC/AUPRC.")
    if len(clean_negatives) < len(pos_list):
        raise ValueError(
            f"Clean negative pool ({len(clean_negatives)}) is smaller than positives ({len(pos_list)})."
        )

    pos_arr = np.array([pred_scores.get(e, 0.0) for e in pos_list], dtype=np.float64)
    neg_arr = np.array([pred_scores.get(e, 0.0) for e in clean_negatives], dtype=np.float64)

    full_labels = np.concatenate(
        [np.ones(len(pos_arr), dtype=np.int32), np.zeros(len(neg_arr), dtype=np.int32)]
    )
    full_scores = np.concatenate([pos_arr, neg_arr])

    rng = np.random.default_rng(seed)
    n_pos = len(pos_arr)
    sampled_labels = np.concatenate(
        [np.ones(n_pos, dtype=np.int32), np.zeros(n_pos, dtype=np.int32)]
    )

    boot_metrics: dict[str, list[float]] = {
        "Sampled_AUROC": [],
        "Sampled_AUPRC": [],
        "Sampled_F1": [],
        "Sampled_Precision": [],
        "Sampled_Recall": [],
        "Sampled_Accuracy": [],
    }
    for _ in range(n_bootstraps):
        pick = rng.choice(len(neg_arr), size=n_pos, replace=False)
        s_scores = np.concatenate([pos_arr, neg_arr[pick]])
        s_preds = (s_scores >= threshold).astype(np.int32)
        boot_metrics["Sampled_AUROC"].append(roc_auc_score(sampled_labels, s_scores))
        boot_metrics["Sampled_AUPRC"].append(
            average_precision_score(sampled_labels, s_scores)
        )
        boot_metrics["Sampled_F1"].append(
            f1_score(sampled_labels, s_preds, zero_division=0)
        )
        boot_metrics["Sampled_Precision"].append(
            precision_score(sampled_labels, s_preds, zero_division=0)
        )
        boot_metrics["Sampled_Recall"].append(
            recall_score(sampled_labels, s_preds, zero_division=0)
        )
        boot_metrics["Sampled_Accuracy"].append(
            accuracy_score(sampled_labels, s_preds)
        )

    results: dict[str, float | int] = {
        "n_test_positives": n_pos,
        "n_clean_negatives": len(neg_arr),
        "n_bootstraps": n_bootstraps,
        "threshold": threshold,
    }
    for key, vals in boot_metrics.items():
        results[key] = round(float(np.mean(vals)), 6)

    results["Full_AUROC"] = round(float(roc_auc_score(full_labels, full_scores)), 6)
    results["Full_AUPRC"] = round(
        float(average_precision_score(full_labels, full_scores)), 6
    )
    results["Full_EPR_at_gt"] = round(compute_epr(pos_arr, neg_arr, k=n_pos), 6)
    results["Full_EPR_at_100"] = round(compute_epr(pos_arr, neg_arr, k=100), 6)
    return results


def run_selftest() -> None:
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(100)]
    tfs = genes[:5]
    test_pos = {(tfs[i], genes[5 + j]) for i in range(5) for j in range(6)}
    clean_negs = build_clean_negative_pool(genes, tfs, test_pos, set(), set())
    scores = {
        (s, t): float(
            np.clip((0.78 if (s, t) in test_pos else 0.22) + rng.normal(0.0, 0.12), 0.0, 1.0)
        )
        for s, t in (test_pos | set(clean_negs))
    }
    metrics = evaluate_predictions(
        test_positives=test_pos,
        pred_scores=scores,
        clean_negatives=clean_negs,
        n_bootstraps=100,
        threshold=0.3,
    )
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted GRN edge scores.")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic CPU check.")
    parser.add_argument("--predictions", type=Path, help="Model output source,target,score CSV.")
    parser.add_argument("--test-pos", type=Path, help="master_test_*.csv or positive edges CSV.")
    parser.add_argument(
        "--clean-neg-pool",
        type=Path,
        default=None,
        help="Official clean_evaluation_pool_all_pairs_*.csv from Zenodo.",
    )
    parser.add_argument("--genes", type=Path, default=None, help="Gene list CSV (fallback).")
    parser.add_argument("--tfs", type=Path, default=None, help="Optional TF list CSV (fallback).")
    parser.add_argument("--train-val-pos", type=Path, default=None)
    parser.add_argument("--train-val-neg", type=Path, default=None)
    parser.add_argument("--bootstraps", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    if not (args.predictions and args.test_pos and (args.clean_neg_pool or args.genes)):
        parser.error(
            "--predictions, --test-pos, and either --clean-neg-pool or --genes are required."
        )

    test_pos = load_edge_set(args.test_pos, only_positive=True)
    if args.clean_neg_pool:
        clean_negs = sorted(load_edge_set(args.clean_neg_pool) - test_pos)
    else:
        genes = pd.read_csv(args.genes).iloc[:, 0].astype(str).tolist()
        tfs = pd.read_csv(args.tfs).iloc[:, 0].astype(str).tolist() if args.tfs else []
        clean_negs = build_clean_negative_pool(
            genes=genes,
            tfs=tfs,
            test_positives=test_pos,
            train_val_positives=load_edge_set(args.train_val_pos, only_positive=True),
            train_val_negatives=load_edge_set(args.train_val_neg),
        )

    metrics = evaluate_predictions(
        test_positives=test_pos,
        pred_scores=load_prediction_scores(args.predictions),
        clean_negatives=clean_negs,
        n_bootstraps=args.bootstraps,
        threshold=args.threshold,
        seed=args.seed,
    )
    rendered = json.dumps(metrics, indent=2)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
