"""Train the gated ITHP-DPDF dual-path model on MOSI or MOSEI."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DebertaV2Config, get_linear_schedule_with_warmup

from data import get_tokenizer, load_splits, make_dataset, unpack_batch
from deberta_ITHP import ITHP_DeBertaForSequenceClassification
from evaluate_checkpoint import (
    compute_metrics,
    load_model_state,
    predict_epoch,
    read_checkpoint,
)
from global_configs import (
    DEFAULT_CHECKPOINT_DIRS,
    MODALITY_DIMS,
    model_defaults,
    resolve_device,
)


def parse_args(default_dataset):
    dataset_parser = argparse.ArgumentParser(add_help=False)
    dataset_parser.add_argument(
        "--dataset", choices=MODALITY_DIMS, default=default_dataset
    )
    dataset_args, _ = dataset_parser.parse_known_args()
    defaults = model_defaults(dataset_args.dataset)

    parser = argparse.ArgumentParser(description=__doc__, parents=[dataset_parser])
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument(
        "--checkpoint_dir", type=Path,
        default=Path(DEFAULT_CHECKPOINT_DIRS[dataset_args.dataset]),
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index].")
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--dev_batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--gradient_accumulation_step", type=int, default=1)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=128)
    for key, default in defaults.items():
        parser.add_argument(f"--{key}", type=type(default), default=default)

    args = parser.parse_args()
    for name in (
        "train_batch_size", "dev_batch_size", "test_batch_size",
        "n_epochs", "gradient_accumulation_step",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive.")
    return args


def set_random_seed(seed):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(args):
    splits = load_splits(args.data_path)
    tokenizer = get_tokenizer(args.model)
    batch_sizes = (args.train_batch_size, args.dev_batch_size, args.test_batch_size)
    loaders = []
    for split, batch_size in zip(("train", "dev", "test"), batch_sizes):
        features = make_dataset(
            splits[split], tokenizer, args.dataset, args.max_seq_length
        )
        loaders.append(DataLoader(
            features,
            batch_size=batch_size,
            shuffle=split == "train" or args.dataset == "mosei",
        ))
    return loaders


def prepare_optimizer(model, train_size, args):
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    decay_parameters, other_parameters = [], []
    for name, parameter in model.named_parameters():
        if any(key in name for key in no_decay):
            other_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    optimizer = AdamW(
        [
            {"params": decay_parameters, "weight_decay": 0.01},
            {"params": other_parameters, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
    )
    # Keep the scheduler length used by the experiment training entries.
    steps_per_epoch = train_size // (
        args.train_batch_size * args.gradient_accumulation_step
    )
    steps = steps_per_epoch * args.n_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_proportion * steps,
        num_training_steps=steps,
    )
    return optimizer, scheduler


def train_epoch(model, loader, optimizer, scheduler, device, args):
    model.train()
    total_loss = 0.0
    ib_weight = 2 / (args.p_beta + args.p_gamma)
    accumulation_steps = args.gradient_accumulation_step
    for step, batch in enumerate(tqdm(loader, desc="Train"), start=1):
        input_ids, input_mask, visual, acoustic, labels = unpack_batch(batch, device)
        logits, ib_loss, *_ = model(input_ids, visual, acoustic, input_mask)
        loss = F.mse_loss(logits.flatten(), labels.flatten()) + ib_weight * ib_loss
        loss = loss / accumulation_steps
        loss.backward()
        total_loss += loss.item()
        if step % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return total_loss / len(loader)


def evaluate(model, loader, device, description):
    predictions, labels, loss = predict_epoch(model, loader, device, description)
    return {"loss": loss, **compute_metrics(predictions, labels)}


def is_better(metrics, previous, primary):
    if previous is None:
        return True
    acc_delta = metrics["acc_2"] - previous["acc_2"]
    mae_gain = previous["mae"] - metrics["mae"]
    primary_gain, secondary_gain = (
        (acc_delta, mae_gain) if primary == "acc" else (mae_gain, acc_delta)
    )
    tolerance = 1e-12
    return primary_gain > tolerance or (
        abs(primary_gain) <= tolerance and secondary_gain > tolerance
    )


def save_checkpoint(path, model, args, epoch, dev_metrics=None):
    payload = {
        "epoch": epoch,
        "dataset": args.dataset,
        "model_config": {
            key: getattr(args, key) for key in model_defaults(args.dataset)
        },
        "backbone_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
    }
    if dev_metrics is not None:
        payload["dev_metrics"] = {"acc": dev_metrics["acc_2"], **dev_metrics}
    torch.save(payload, path)


def format_metrics(metrics):
    return ", ".join(f"{name}={value:.6f}" for name, value in metrics.items())


def train(model, loaders, optimizer, scheduler, device, args):
    train_loader, dev_loader, test_loader = loaders
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: args.checkpoint_dir / f"{name}.pth"
        for name in ("final_epoch", "best_dev_acc", "best_dev_mae")
    }
    best = {"acc": None, "mae": None}
    for epoch in range(1, args.n_epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, scheduler, device, args)
        metrics = evaluate(model, dev_loader, device, "Dev")
        for primary in best:
            if is_better(metrics, best[primary], primary):
                best[primary] = metrics
                save_checkpoint(
                    paths[f"best_dev_{primary}"], model, args, epoch, metrics
                )
        print(f"Epoch {epoch} train_loss={loss:.6f} dev {format_metrics(metrics)}")

    save_checkpoint(paths["final_epoch"], model, args, args.n_epochs)
    for name, path in paths.items():
        state_dict, metadata = read_checkpoint(path)
        load_model_state(model, state_dict)
        del state_dict
        metrics = evaluate(model, test_loader, device, name)
        print(f"{name} test (epoch {metadata['epoch']}) {format_metrics(metrics)}")


def main(default_dataset="mosi"):
    args = parse_args(default_dataset)
    device = resolve_device(args.device)
    set_random_seed(args.seed)
    print(f"Dataset {args.dataset}, device {device}, seed {args.seed}")
    loaders = make_loaders(args)
    config = DebertaV2Config.from_pretrained(args.model, num_labels=1)
    model = ITHP_DeBertaForSequenceClassification(
        config, args, pretrained_backbone=True
    ).to(device)
    optimizer, scheduler = prepare_optimizer(model, len(loaders[0].dataset), args)
    train(model, loaders, optimizer, scheduler, device, args)


if __name__ == "__main__":
    main()
