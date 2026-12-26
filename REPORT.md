# Benchmarking GRNFormer Against Recent AI Methods for Gene Regulatory Network Inference

## Repository and Dataset URLs
- **Benchmark GitHub repository:** [John888666/grnformer-benchmark](https://github.com)
- **GRNFormer source & pretrained checkpoint:** [BioinfoMachineLearning/GRNformer](https://github.com)
- **GRNFormer evaluation splits & clean negative pools (Zenodo):** [Zenodo Record 18868395](https://zenodo.org)
- **HyperG-VAE repository:** [guangxinsuuu/HyperG-VAE](https://github.com)
- **GT-GRN repository & bundled BEELINE `mESC` / `hESC` expression data:** [Netralab/GT-GRN](https://github.com)

## 1. Methods Used
- **GRNFormer** (*Bioinformatics*, 2026) — TF-Walker local co-expression subgraph extraction, Gene-Transcoder (`Conv1d` + Transformer), and GraViTAE variational graph transformer autoencoder (pretrained checkpoint `GRNFormer_epoch=26_valid_loss=0.645546.ckpt`, zero-shot inference).
- **HyperG-VAE** (*Cell Reports Methods*, 2025) — Hypergraph variational autoencoder with structural equation modeling (`non_celltype_GRN` task).
- **GT-GRN** (*Briefings in Bioinformatics*, 2025) — Graph transformer combining expression and global network embeddings (run in a dedicated Python 3.8 + DGL environment on the GPU machine).
- **Pearson Correlation Baseline (`pearson_baseline`)** — Unsigned `|Pearson r|` on `arcsinh`-normalized expression counts as a non-neural reference floor.

## 2. Datasets Used
- **CPU smoke-test slice (`mESC_real_100`):** `100` genes (`8` active TFs), `50` cells sliced from real BEELINE `mESC` (`TFs+500` `BL--ExpressionData.csv`), paired with `76` held-out positive edges and `716` clean negative TF–target pairs from `master_test_mESC_specific_chipseq_tf500.csv`.
- **Full GPU evaluation suite (`full_gpu`):** Held-out BEELINE scRNA-seq (`mESC` and `mHSC-L` across `500`, `1000`, `TFs+500`, and `TFs+1000` subsets against cell-type-specific ChIP-seq, non-specific ChIP-seq, and STRING) using Zenodo's pre-filtered `clean_evaluation_pool_all_pairs_*.csv` pools, plus zero-shot DREAM5 bulk RNA-seq (*E. coli* and *S. cerevisiae*).

## 3. Benchmarking Procedure
- All methods read identical gene-by-cell expression CSVs and TF lists via `02_run_wrapper.py` and output standardized `source,target,score` edge lists (self-loops removed, edge weights converted to magnitudes via `.abs()`).
- Cross-device execution: `resolve_device("auto")` runs on CPU for local verification (with `.cuda()` calls mapped to `.to(device)`) and switches to CUDA on the lab GPU, polling peak child-process GPU memory via `nvidia-smi` (`0.2s` interval).
- All methods on a given benchmark slice are scored by `03_evaluate.py` against the exact same positive edge set and clean negative pool.

## 4. Evaluation Metrics
- **100-bootstrap 1:1 sampled metrics:** `Sampled_AUROC`, `Sampled_AUPRC`, `Sampled_F1`, `Sampled_Precision`, `Sampled_Recall`, `Sampled_Accuracy` (binary threshold `0.3`).
- **Full clean-pool metrics:** `Full_AUROC`, `Full_AUPRC`, `Full_EPR_at_gt` (Early Precision Ratio at `k = |E_pos|`), and `Full_EPR_at_100`.
- **Compute efficiency:** Wall-clock runtime (seconds) and peak GPU VRAM (MB).

## 5. Results

### 5.1 Local CPU Pipeline Verification (`mESC_real_100`, 76 positives, 716 clean negatives)
*Note: HyperG-VAE ran with `--n_epochs 2` solely to verify CPU pipeline execution before full training on GPU; raw structural equation weights (`~0.012`) sit below `0.3`, so threshold-free ranking metrics (`AUROC`, `AUPRC`, `EPR`) reflect ranking quality.*

| Method | Sampled_AUROC | Sampled_AUPRC | Full_AUROC | Full_AUPRC | Full_EPR_at_gt |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRNFormer (pretrained) | TBD | TBD | TBD | TBD | TBD |
| HyperG-VAE (`n_epochs=2`) | 0.423400 | 0.474138 | 0.427154 | 0.096764 | 0.685596 |
| `pearson_baseline` | 0.594401 | 0.580765 | 0.590902 | 0.124995 | 1.234072 |

### 5.2 Full Lab GPU Benchmark (`TFs+500`, `TFs+1000`, `500`, `1000`)

| Method | Dataset | Sampled_AUROC | Sampled_AUPRC | Sampled_F1 | Full_AUROC | Full_AUPRC | Full_EPR_at_gt | Runtime (s) | Peak VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRNFormer | mESC (`TFs+500`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| HyperG-VAE | mESC (`TFs+500`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| GT-GRN | mESC (`TFs+500`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `pearson_baseline` | mESC (`TFs+500`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 6. Conclusions
- **Balanced vs. full-pool evaluation:** `1:1` bootstrapped `Sampled_AUPRC` hides extreme edge sparsity, whereas `Full_AUPRC` and `EPR` penalize false positives across all non-interacting TF–target pairs.
- **Score-scale calibration:** Models outputting raw regression/SEM weights (such as HyperG-VAE) require per-model score normalization before applying a fixed probability cutoff (e.g., `0.3`) for `F1`, `Precision`, and `Recall`.
- **Deployment trade-offs:** Complete final accuracy-vs-VRAM conclusions after populating Section 5.2 from the lab GPU sweep.
