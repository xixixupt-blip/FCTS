# ITHP-DPDF Dual Path with Learnable Global Queries

This model predicts a sentiment score from text, acoustic features, and visual
features. The global path applies learnable queries to the ITHP bottleneck
sequence. The local path uses contextualized text to attend to the concatenated
acoustic and visual sequences. A learned gate combines both paths before
regression.

## Setup

The reference environment uses Python 3.8 and PyTorch 2.0.0. Run the following
commands from the project directory.

```bash
python -m pip install -r requirements.txt
```

Training initializes the text encoder from `microsoft/deberta-v3-base`.
Use `--model` to supply a local DeBERTa-v3 directory containing its config,
tokenizer, and pretrained weights. Inference loads the encoder weights from the
trained checkpoint and uses the same tokenizer source as training.

## Input data

Supply your own word-aligned CMU-MOSI or CMU-MOSEI features through
`--data_path`. Use a pickle file from a trusted source. The file contains
`train`, `dev`, and `test` splits. Standalone inference uses `test` only.

Each split is a sequence of samples with this layout.

```text
((words, visual_features, acoustic_features), sentiment_score, segment_id)
```

| Input | Expected shape or type |
| --- | --- |
| `words` | Ordered sequence of `N` word strings |
| `visual_features` | `(N, 47)` for MOSI or `(N, 35)` for MOSEI |
| `acoustic_features` | `(N, 74)` for both datasets |
| `sentiment_score` | Scalar or single-element numeric array |
| `segment_id` | Sample metadata, ignored by the model |

Each word's features are repeated for its DeBERTa subtokens. Sequences are
truncated and padded to 50 positions by default, including `[CLS]` and
`[SEP]`. Acoustic and visual features are min-max normalized separately over
each batch, so batch size and sample order matter for metric reproduction.
See the upstream data preparation instructions. [MAG-BERT data setup](https://github.com/WasifurRahman/BERT_multimodal_transformer#usage)

## Training

```bash
python train.py --dataset mosi --data_path /path/to/mosi.pkl --device cuda:0
python train_mosei.py --data_path /path/to/mosei.pkl --device cuda:0
```

| Default | MOSI | MOSEI |
| --- | --- | --- |
| ITHP first bottleneck dimension (`B0_dim`) | 64 | 64 |
| Local / global attention heads | 12 / 4 | 8 / 8 |
| Dev and test shuffling during training | Off | On |
| Checkpoint directory | `checkpoints_ithp_dpdf_globalquery` | `checkpoints_ithp_dpdf_globalquery_mosei` |

Both use 30 epochs, seed 128, learning rate `1e-5`, train batch size 8, and
dev/test batch size 128. See `global_configs.py` for the dataset and model
defaults and `python train.py --help` for training arguments.

Training writes `final_epoch.pth`, `best_dev_acc.pth`, and
`best_dev_mae.pth`. Checkpoint selection uses dev Acc-2 or dev MAE, with the
other metric as the tiebreaker. At the end of training, each checkpoint is
evaluated on the test split.

## Inference

```bash
python evaluate_checkpoint.py \
  --dataset mosi \
  --data_path /path/to/mosi.pkl \
  --checkpoint checkpoints_ithp_dpdf_globalquery/best_dev_acc.pth \
  --device cuda:0

python evaluate_checkpoint.py \
  --dataset mosei \
  --data_path /path/to/mosei.pkl \
  --checkpoint checkpoints_ithp_dpdf_globalquery_mosei/best_dev_mae.pth \
  --device cuda:0
```

Standalone inference uses the dataset's original test order. It prints Acc-2,
Acc-7, MAE, Pearson correlation, weighted F1, and batch-averaged MSE.
Acc-7 and MSE use all samples. Acc-2, MAE, correlation, and F1 exclude samples
with a zero sentiment label by default. Pass `--use_zero` to include them.

Legacy gated checkpoints are supported. The evaluator infers tensor dimensions
from their weight shapes. If a legacy run changed the attention head counts,
residual scale, tokenizer, or sequence length, supply the original values
through the CLI. For standalone prediction scores from Python, use
`load_model` and `predict_epoch` from `evaluate_checkpoint.py`.

## Upstream code

`ITHP.py` is adapted from the authors' implementation. Verify its
redistribution terms before making this folder public. [ITHP source](https://github.com/joshuaxiao98/ITHP)

The dual-path design also draws on DPDF-LQ. [DPDF-LQ source](https://github.com/ZhouMiaoGX/DPDF-LQ)
