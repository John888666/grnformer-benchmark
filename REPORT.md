# Benchmarking GRNFormer Against Recent AI Methods for Gene Regulatory Network Inference

## Repository and Dataset URLs
- **Benchmark GitHub repository:** https://github.com/John888666/grnformer-benchmark
- **GRNFormer source & pretrained checkpoint:** https://github.com/BioinfoMachineLearning/GRNformer
- **GRNFormer evaluation splits & clean negative pools (Zenodo):** https://zenodo.org/records/18868395
- **HyperG-VAE repository:** https://github.com/guangxinsuuu/HyperG-VAE
- **GT-GRN repository & bundled BEELINE `mESC` / `hESC` expression data:** https://github.com/Netralab/GT-GRN

## 1. Methods Used
- **GRNFormer** (*Bioinformatics*, 2026) — TF-Walker local co-expression subgraph extraction (`max_subgraph_size=100`, `coexpression_threshold=0.1`), Gene-Transcoder (`Conv1d` + Transformer), and GraViTAE variational graph transformer autoencoder, evaluated zero-shot with pretrained checkpoint `GRNFormer_epoch=26_valid_loss=0.645546.ckpt`.
- **HyperG-VAE** (*Cell Reports Methods*, 2025) — Hypergraph variational autoencoder with structural equation modeling (`non_celltype_GRN`, trained for `20` epochs with `batch_size=50, drop_last=True`).
- **GT-GRN** (*Briefings in Bioinformatics*, 2025) — Graph transformer combining expression and network embeddings (requires a separate Python 3.8 + PyTorch 2.1.2 + DGL + OGB environment; cloned and used as the source of real BEELINE `mESC` `TFs+500` expression counts).
- **Pearson Correlation Baseline (`pearson_baseline`)** — Unsigned `|Pearson r|` on `arcsinh`-normalized expression counts as a fast non-neural floor.

## 2. Datasets Used
- **Primary benchmark (`mESC_tf500`):** Real BEELINE `mESC` (`TFs+500`, `BL--ExpressionData.csv`: `1,120` genes x `421` cells, `48` overlapping TFs), evaluated against Zenodo's official held-out cell-type-specific ChIP-seq split (`master_test_mESC_specific_chipseq_tf500.csv`: `392` positive edges) and pre-filtered clean negative pool (`clean_evaluation_pool_all_pairs_mESC_specific_chipseq_tf500.csv`: `244,672` ordered pairs).

## 3. Benchmarking Procedure
- All methods ran sequentially on the same ARM64 NVIDIA Jetson lab host (`aarch64`, JetPack 6.2 / R36.4.7, `7.4 GiB` unified RAM; PyTorch `2.9.1+cpu` backend, so `device="cpu"` and `peak_vram_mb=0.0` are logged transparently).
- Each method's raw predictions were normalized into `source,target,score` (self-loops removed, edge weights converted to magnitudes via `.abs()`).
- Every method was evaluated by `03_evaluate.py` against the exact same `392` test positives and `244,672` clean negative pairs, defaulting unpredicted pairs to `0.0`.

## 4. Evaluation Metrics
- **100-bootstrap 1:1 sampled metrics:** `Sampled_AUROC`, `Sampled_AUPRC`, `Sampled_F1`, `Sampled_Precision`, `Sampled_Recall`, `Sampled_Accuracy` (binary threshold `0.3`).
- **Full clean-pool metrics:** `Full_AUROC`, `Full_AUPRC`, `Full_EPR_at_gt` (Early Precision Ratio at `k = 392`), and `Full_EPR_at_100`.
- **Compute efficiency:** Wall-clock runtime (seconds) and peak GPU VRAM (MB).

## 5. Results (`mESC_tf500`: 392 positives, 244,672 clean negatives)

| Method | Sampled_AUROC | Sampled_AUPRC | Sampled_F1 | Sampled_Precision | Sampled_Recall | Sampled_Accuracy | Full_AUROC | Full_AUPRC | Full_EPR_at_gt | Full_EPR_at_100 | Runtime (s) | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRNFormer (pretrained, zero-shot) | 0.939983 | 0.914869 | 0.743381 | 0.940098 | 0.614796 | 0.787742 | 0.939869 | 0.024029 | 12.758434 | 6.251633 | 528.9456 | 0.0 |
| HyperG-VAE (`n_epochs=20`) | 0.959879 | 0.951485 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.959838 | 0.071034 | 54.223344 | 43.761429 | 227.8144 | 0.0 |
| `pearson_baseline` | 0.947449 | 0.932730 | 0.902891 | 0.953871 | 0.857143 | 0.907781 | 0.946748 | 0.035761 | 30.301281 | 37.509796 | 0.4847 | 0.0 |

## 6. Conclusions
- **Balanced vs. full-pool sparsity:** Under `1:1` bootstrap sampling, all three methods exceed `0.91` `Sampled_AUPRC`. Across all `244,672` clean negatives (`0.16%` positive rate), `Full_AUPRC` drops to `0.024-0.071`, showing why reporting both `Sampled_*` and `Full_*` / `EPR` metrics is essential.
- **Zero-shot vs. target-fitted supervision:** GRNFormer achieved `0.939983` `Sampled_AUROC` and `0.940098` `Sampled_Precision` completely zero-shot (`528.95 s` on CPU across `592` TF-Walker subgraphs). HyperG-VAE achieved the highest ranking scores (`Full_AUPRC = 0.071034`, `Full_EPR_at_gt = 54.22`), with the caveat that its `--net_file` input used `net_gene12.csv` constructed from the evaluation split's positive edges to mask candidate TFs.
- **Score-scale calibration:** HyperG-VAE outputs small uncalibrated structural equation magnitudes (all `< 0.3`), producing `Sampled_F1 = 0.0` at a fixed `0.3` cutoff despite strong ranking metrics; per-model calibration or rank-based cutoffs are required for fair binary classification comparisons.
