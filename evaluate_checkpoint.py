"""Run test-set inference from a trained gated dual-path checkpoint."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DebertaV2Config

from data import get_tokenizer, load_splits, make_dataset, unpack_batch
from deberta_ITHP import ITHP_DeBertaForSequenceClassification
from global_configs import MODALITY_DIMS, model_defaults, resolve_device


@torch.no_grad()
def predict_epoch(model, loader, device, desc="Test inference"):
    model.eval()
    predictions, labels, losses = [], [], []
    for batch in tqdm(loader, desc=desc):
        input_ids, input_mask, visual, acoustic, targets = unpack_batch(batch, device)
        logits, *_ = model(input_ids, visual, acoustic, input_mask)
        logits = logits.flatten()
        targets = targets.flatten()
        losses.append(F.mse_loss(logits, targets).item())
        predictions.extend(logits.cpu().tolist())
        labels.extend(targets.cpu().tolist())
    return np.asarray(predictions), np.asarray(labels), float(np.mean(losses))


def compute_metrics(predictions, labels, use_zero=False):
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    acc_7 = accuracy_score(
        np.clip(np.rint(labels), -3, 3).astype(np.int64),
        np.clip(np.rint(predictions), -3, 3).astype(np.int64),
    )

    if not use_zero:
        selected = labels != 0
        predictions = predictions[selected]
        labels = labels[selected]
        if not len(labels):
            raise ValueError(
                "This split has only zero labels. Use --use_zero for inference metrics."
            )

    mae = np.mean(np.abs(predictions - labels))
    if len(labels) < 2 or np.std(predictions) == 0 or np.std(labels) == 0:
        corr = 0.0
    else:
        corr = np.corrcoef(predictions, labels)[0, 1]

    binary_predictions = predictions >= 0
    binary_labels = labels >= 0
    acc_2 = accuracy_score(binary_labels, binary_predictions)
    f1 = f1_score(binary_labels, binary_predictions, average="weighted")
    return {
        "acc_2": float(acc_2),
        "acc_7": float(acc_7),
        "mae": float(mae),
        "corr": float(corr),
        "f1": float(f1),
    }


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        metadata = {
            key: value for key, value in checkpoint.items() if key != "model_state_dict"
        }
    else:
        state_dict, metadata = checkpoint, {}
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict, metadata


def load_model_state(model, state_dict):
    # This buffer was persistent in some Transformers versions.
    legacy_buffer = "dberta.model.embeddings.position_ids"
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = set(incompatible.missing_keys) - {legacy_buffer}
    unexpected = set(incompatible.unexpected_keys) - {legacy_buffer}
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match the dual-path model. "
            f"Missing keys: {sorted(missing)}. Unexpected keys: {sorted(unexpected)}."
        )


def infer_architecture(state_dict):
    return {
        "inter_dim": state_dict["dberta.ITHP.encoder1.0.weight"].shape[0],
        "B0_dim": state_dict["dberta.ITHP.encoder1.3.weight"].shape[0] // 2,
        "B1_dim": state_dict["dberta.ITHP.encoder2.3.weight"].shape[0] // 2,
        "dual_path_hidden_dim": state_dict["dberta.global_proj.weight"].shape[0],
        "global_query_len": state_dict["dberta.global_query"].shape[1],
    }


def load_model(path, dataset, device, **overrides):
    state_dict, metadata = read_checkpoint(path)
    if metadata.get("dataset", dataset) != dataset:
        raise ValueError(
            f"Checkpoint dataset {metadata['dataset']} differs from {dataset}."
        )

    options = model_defaults(dataset)
    options.update(metadata.get("model_config", {}))
    options.update(infer_architecture(state_dict))
    options.update(
        {key: value for key, value in overrides.items() if value is not None}
    )
    if "backbone_config" in metadata:
        config = DebertaV2Config.from_dict(metadata["backbone_config"])
    else:
        config = DebertaV2Config.from_pretrained(options["model"], num_labels=1)
    model = ITHP_DeBertaForSequenceClassification(
        config, SimpleNamespace(dataset=dataset, **options)
    )
    load_model_state(model, state_dict)
    return model.to(device).eval(), options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=MODALITY_DIMS, required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index].")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--model", help="Hugging Face tokenizer ID or local directory.")
    parser.add_argument("--max_seq_length", type=int)
    parser.add_argument("--local_heads", type=int)
    parser.add_argument("--global_heads", type=int)
    parser.add_argument("--global_text_residual_scale", type=float)
    parser.add_argument(
        "--use_zero", action="store_true",
        help="Include zero labels in Acc-2, F1, MAE and correlation.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive.")
    device = resolve_device(args.device)
    model, options = load_model(
        args.checkpoint,
        args.dataset,
        device,
        model=args.model,
        max_seq_length=args.max_seq_length,
        local_heads=args.local_heads,
        global_heads=args.global_heads,
        global_text_residual_scale=args.global_text_residual_scale,
    )
    tokenizer = get_tokenizer(options["model"])
    dataset = make_dataset(
        load_splits(args.data_path)["test"],
        tokenizer,
        args.dataset,
        options["max_seq_length"],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    predictions, labels, mse_loss = predict_epoch(model, loader, device)
    metrics = compute_metrics(predictions, labels, use_zero=args.use_zero)
    metrics["mse_loss"] = mse_loss
    print("TEST " + ", ".join(f"{key}={value:.6f}" for key, value in metrics.items()))
    print(json.dumps({
        "dataset": args.dataset,
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "num_test_samples": labels.size,
        "num_nonzero_labels": int(np.count_nonzero(labels)),
        "use_zero": args.use_zero,
        "model_config": options,
        "metrics": metrics,
    }, indent=2))


if __name__ == "__main__":
    main()
