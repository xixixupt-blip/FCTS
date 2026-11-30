"""Prepare word-aligned multimodal features for DeBERTa."""

import pickle

import numpy as np
import torch
from torch.utils.data import TensorDataset
from transformers import DebertaV2Tokenizer

from global_configs import MODALITY_DIMS


def load_splits(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def get_tokenizer(model_name):
    return DebertaV2Tokenizer.from_pretrained(model_name)


def make_dataset(examples, tokenizer, dataset, max_seq_length):
    if max_seq_length < 2:
        raise ValueError("max_seq_length must accommodate [CLS] and [SEP].")
    if not len(examples):
        raise ValueError(f"The {dataset} split is empty.")

    acoustic_dim, visual_dim = MODALITY_DIMS[dataset]
    shape = (len(examples), max_seq_length)
    input_ids = np.zeros(shape, dtype=np.int64)
    input_mask = np.zeros(shape, dtype=np.int64)
    visual = np.zeros((*shape, visual_dim), dtype=np.float32)
    acoustic = np.zeros((*shape, acoustic_dim), dtype=np.float32)
    labels = np.empty(len(examples), dtype=np.float32)

    for i, ((words, word_visual, word_acoustic), label, _) in enumerate(examples):
        word_visual = np.asarray(word_visual)
        word_acoustic = np.asarray(word_acoustic)
        if (
            word_visual.shape != (len(words), visual_dim)
            or word_acoustic.shape != (len(words), acoustic_dim)
        ):
            raise ValueError(
                f"{dataset} sample {i} must have one visual row ({visual_dim}) "
                f"and one acoustic row ({acoustic_dim}) per word."
            )
        tokens = []
        inversions = []
        for word_index, word in enumerate(words):
            subtokens = tokenizer.tokenize(word)
            tokens.extend(subtokens)
            inversions.extend([word_index] * len(subtokens))

        tokens = tokens[: max_seq_length - 2]
        word_indices = np.asarray(inversions[: len(tokens)], dtype=np.int64)
        token_ids = tokenizer.convert_tokens_to_ids(
            [tokenizer.cls_token, *tokens, tokenizer.sep_token]
        )
        input_ids[i, : len(token_ids)] = token_ids
        input_mask[i, : len(token_ids)] = 1
        visual[i, 1 : 1 + len(tokens)] = word_visual[word_indices]
        acoustic[i, 1 : 1 + len(tokens)] = word_acoustic[word_indices]
        labels[i] = np.asarray(label).item()

    return TensorDataset(
        torch.from_numpy(input_ids),
        torch.from_numpy(input_mask),
        torch.from_numpy(visual),
        torch.from_numpy(acoustic),
        torch.from_numpy(labels),
    )


def normalize_modality(features):
    minimum = features.min()
    return (features - minimum) / (features.max() - minimum + 1e-8)


def unpack_batch(batch, device):
    input_ids, input_mask, visual, acoustic, labels = (
        tensor.to(device) for tensor in batch
    )
    return (
        input_ids,
        input_mask,
        normalize_modality(visual),
        normalize_modality(acoustic),
        labels,
    )
