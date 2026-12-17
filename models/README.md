# Frozen learned null

`v4all_params.pkl`: the masked-autoencoder null used for the whole archive search (phase 1 and phase 2a).

- **Recipe:** v3 (`--noleak --tail-frac 0.25 --jitter 0.3,0.3`, 12k steps), then the v4 shared-offset head
  (`--shared`, 4k steps, trunk frozen).
- **Training data:** the 13 development fields (3262 stars, 1.1×10⁷ plate rows; 15% random star split for
  validation). The archive fields are at least 3° from all of them, so they were never seen in training.
- **Config:** d = 64, 4 heads, 4 layers, MLP ratio 4, 16 Fourier pairs.
- **Loading:** `dasch_century.mae.load_params(path)`. Search with
  `python -m dasch_century.mae_search search models/v4all_params.pkl <out_prefix> <field>_mae.npz --noleak --ends`.

`v4all_log.csv` is the training log.
