"""Dataset dimensions and defaults shared by training and inference."""

import torch


MODALITY_DIMS = {
    "mosi": (74, 47),
    "mosei": (74, 35),
}

DATASET_MODEL_DEFAULTS = {
    "mosi": {"local_heads": 12, "global_heads": 4},
    "mosei": {"local_heads": 8, "global_heads": 8},
}

DEFAULT_CHECKPOINT_DIRS = {
    "mosi": "checkpoints_ithp_dpdf_globalquery",
    "mosei": "checkpoints_ithp_dpdf_globalquery_mosei",
}


def model_defaults(dataset):
    return {
        "model": "microsoft/deberta-v3-base",
        "max_seq_length": 50,
        "dropout_prob": 0.5,
        "inter_dim": 256,
        "drop_prob": 0.3,
        "p_lambda": 0.3,
        "p_beta": 8.0,
        "p_gamma": 32.0,
        "B0_dim": 64,
        "B1_dim": 64,
        "dual_path_hidden_dim": 768,
        "global_text_residual_scale": 0.0,
        "local_dropout_prob": 0.1,
        "path_gate_dropout_prob": 0.1,
        "global_query_len": 1,
        **DATASET_MODEL_DEFAULTS[dataset],
    }


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
