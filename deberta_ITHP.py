import torch
from torch import nn
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    DebertaV2Model,
    DebertaV2PreTrainedModel,
)

from global_configs import MODALITY_DIMS
from ITHP import ITHP


class DPDFLocalPath(nn.Module):
    def __init__(
        self,
        text_dim,
        acoustic_dim,
        visual_dim,
        hidden_dim,
        num_heads,
        dropout_prob,
    ):
        super().__init__()
        if num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError("local_heads must be positive and divide the hidden size.")

        ffn_dim = hidden_dim * 2
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.acoustic_proj = nn.Linear(acoustic_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout_prob,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout_prob),
        )

    def forward(self, text_hidden, acoustic, visual, input_mask=None):
        text_proj = self.text_proj(text_hidden)
        acoustic_proj = self.acoustic_proj(acoustic)
        visual_proj = self.visual_proj(visual)
        audio_visual = torch.cat([acoustic_proj, visual_proj], dim=1)

        key_padding_mask = None
        if input_mask is not None:
            invalid = input_mask == 0
            key_padding_mask = torch.cat([invalid, invalid], dim=1)

        attn_out, _ = self.cross_attn(
            query=text_proj,
            key=audio_visual,
            value=audio_visual,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        local_seq = self.norm1(text_proj + self.dropout(attn_out))
        local_seq = self.norm2(local_seq + self.ffn(local_seq))
        return local_seq[:, 0]


class ITHP_DebertaModel(DebertaV2PreTrainedModel):
    def __init__(self, config, multimodal_config, *, pretrained_backbone=False):
        super().__init__(config)
        acoustic_dim, visual_dim = MODALITY_DIMS[multimodal_config.dataset]
        text_dim = config.hidden_size
        hidden_dim = multimodal_config.dual_path_hidden_dim
        local_heads = multimodal_config.local_heads
        global_heads = multimodal_config.global_heads
        local_dropout_prob = multimodal_config.local_dropout_prob
        global_query_len = multimodal_config.global_query_len
        if global_query_len <= 0:
            raise ValueError("global_query_len must be positive.")
        if global_heads <= 0 or hidden_dim % global_heads:
            raise ValueError(
                "global_heads must be positive and divide the hidden size."
            )

        if pretrained_backbone:
            self.model = DebertaV2Model.from_pretrained(multimodal_config.model)
        else:
            self.model = DebertaV2Model(config)

        ITHP_args = {
            "X0_dim": text_dim,
            "X1_dim": acoustic_dim,
            "X2_dim": visual_dim,
            "B0_dim": multimodal_config.B0_dim,
            "B1_dim": multimodal_config.B1_dim,
            "inter_dim": multimodal_config.inter_dim,
            "drop_prob": multimodal_config.drop_prob,
            "p_beta": multimodal_config.p_beta,
            "p_gamma": multimodal_config.p_gamma,
            "p_lambda": multimodal_config.p_lambda,
        }

        self.ITHP = ITHP(ITHP_args)
        self.global_proj = nn.Linear(multimodal_config.B1_dim, hidden_dim)
        self.global_text_proj = (
            nn.Identity()
            if text_dim == hidden_dim
            else nn.Linear(text_dim, hidden_dim)
        )
        self.global_text_residual_scale = float(
            multimodal_config.global_text_residual_scale
        )
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.global_query = nn.Parameter(torch.empty(1, global_query_len, hidden_dim))
        nn.init.normal_(self.global_query, mean=0.0, std=config.initializer_range)
        self.global_query_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=global_heads,
            dropout=local_dropout_prob,
            batch_first=True,
        )
        self.global_query_norm = nn.LayerNorm(hidden_dim)
        self.global_query_dropout = nn.Dropout(local_dropout_prob)
        self.global_query_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(local_dropout_prob),
            nn.Linear(hidden_dim, 1),
        )
        self.local_path = DPDFLocalPath(
            text_dim=text_dim,
            acoustic_dim=acoustic_dim,
            visual_dim=visual_dim,
            hidden_dim=hidden_dim,
            num_heads=local_heads,
            dropout_prob=local_dropout_prob,
        )
        self.path_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(multimodal_config.path_gate_dropout_prob),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )
        self.dropout = nn.Dropout(multimodal_config.dropout_prob)

    def forward(self, input_ids, visual, acoustic, input_mask=None):
        embedding_output = self.model(
            input_ids,
            attention_mask=input_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        text_hidden = embedding_output.last_hidden_state
        b1, ib_loss, kl_loss_0, mse_0, kl_loss_1, mse_1 = self.ITHP(
            text_hidden, visual, acoustic
        )

        global_seq = self.global_norm(
            self.global_proj(b1)
            + self.global_text_residual_scale
            * self.global_text_proj(embedding_output.hidden_states[0])
        )
        global_query = self.global_query.expand(global_seq.size(0), -1, -1)
        key_padding_mask = input_mask == 0 if input_mask is not None else None
        attn_out, _ = self.global_query_attn(
            query=global_query,
            key=global_seq,
            value=global_seq,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        global_query_out = self.global_query_norm(
            global_query + self.global_query_dropout(attn_out)
        )
        global_query_weight = torch.softmax(
            self.global_query_score(global_query_out).squeeze(-1), dim=-1
        )
        fglobal = torch.sum(
            global_query_weight.unsqueeze(-1) * global_query_out, dim=1
        )

        flocal = self.local_path(text_hidden, acoustic, visual, input_mask)
        path_gate = self.path_gate(torch.cat([fglobal, flocal], dim=-1))
        fused = path_gate[:, 0:1] * fglobal + path_gate[:, 1:2] * flocal
        return self.dropout(fused), ib_loss, kl_loss_0, mse_0, kl_loss_1, mse_1


class ITHP_DeBertaForSequenceClassification(DebertaV2PreTrainedModel):
    def __init__(self, config, multimodal_config, *, pretrained_backbone=False):
        super().__init__(config)
        hidden_dim = multimodal_config.dual_path_hidden_dim
        self.num_labels = config.num_labels
        self.dberta = ITHP_DebertaModel(
            config, multimodal_config, pretrained_backbone=pretrained_backbone
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(multimodal_config.dropout_prob),
            nn.Linear(hidden_dim // 2, config.num_labels),
        )

        self.init_weights()

    def forward(self, input_ids, visual, acoustic, input_mask=None):
        fused, *ib_terms = self.dberta(input_ids, visual, acoustic, input_mask)
        return self.classifier(fused), *ib_terms
