# MABAmetab

**Missingness-Aware and Batch-Aligned Joint Learning for Metabolomics Data Harmonization**

![MABAmetab training and inference with a shared encoder, latent denoising and batch-specific decoders](docs/mabametab.png)

A shared encoder maps metabolite profiles into a latent space. MABAmetab trains the encoder and batch-specific decoders using reconstruction of observed entries, maximum mean discrepancy (MMD) for batch alignment, and diffusion-based denoising.

For imputation, MABAmetab fills missing entries with the original batch decoder and preserves observed values. For correction, it maps profiles to a common scale using a reference decoder. The joint pipeline re-encodes imputed profiles before correction.

## Environment

Python 3.10 · PyTorch 2.7.1 · CUDA 12.6 · Git LFS

```bash
git lfs install
git clone https://github.com/sanjaymar/MABAmetab.git
cd MABAmetab
git lfs pull

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Inference

This release includes data, pretrained weights and inference scripts for Amide and Bioheart. The [previous release with all three datasets](https://github.com/sanjaymar/MABAmetab/tree/1dab674107d0c73d33257963278e28008f6a5883) remains available.

```bash
# Run one task on both datasets
bash run.sh impute
bash run.sh correct
bash run.sh pipeline

# Run all three tasks
bash run.sh all
bash run.sh all --five-seeds

# Evaluate all four masking rates
bash run.sh impute --five-seeds --rates 0.05 0.1 0.2 0.3

# Select a dataset, seed or device
bash run.sh pipeline amide --seed 42 --device cuda:0
bash run.sh correct bioheart --device cpu
```
