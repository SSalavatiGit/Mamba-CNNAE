# Mamba-CNNAE

Small project combining a convolutional autoencoder with a Mamba sequence model.

The idea is pretty straightforward: work in a compressed latent space, train Mamba to forecast future latent windows from past ones, then decode back and check how good the reconstruction is.

## Layout

| file | what it does |
|------|----------------|
| `var.py` | paths + hyperparameters |
| `models.py` | CNN autoencoder (VAE-style) |
| `train.py` | scale / window data, train Mamba |
| `predict.py` | rolling forecast on the test split, unscale |
| `postprocess.py` | decode with the AE, relative error + a few snapshot plots |

## Run order

```bash
python train.py
python predict.py
python postprocess.py
```

Needs a GPU for Mamba (`mamba-ssm`). Paths are set in `var.py` (Colab Drive style right now).

## Setup

```bash
pip install -r requirements.txt
```

`mamba-ssm` / `causal-conv1d` can be picky about CUDA versions — install whatever matches your torch build if the plain pip line fails.

## Notes

- Early stopping on test loss (patience in `var.py`)
- Checkpoint is saved as `MAMBA.pth`
- `predict.py` writes `pred_out.npz` for the postprocess step
