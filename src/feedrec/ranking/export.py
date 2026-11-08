"""Export the MMoE ranker and the two-tower user tower to ONNX for CPU serving."""
from __future__ import annotations

import torch

from ..data import DENSE_COLS, HIST_LEN, Catalog


def export_ranker(model, cat: Catalog, path: str):
    b = 4
    dummy = (torch.ones(b, dtype=torch.long), torch.ones(b, len(cat.item_cat_cards), dtype=torch.long),
             torch.ones(b, len(cat.user_cat_cards), dtype=torch.long), torch.ones(b, HIST_LEN, dtype=torch.long),
             torch.zeros(b, len(DENSE_COLS)))
    names = ["item", "icats", "ucats", "hist", "dense"]
    torch.onnx.export(model.eval(), dummy, path, input_names=names, output_names=["logits"],
                      dynamic_axes={n: {0: "batch"} for n in names + ["logits"]}, opset_version=17, dynamo=False)


class _UserTower(torch.nn.Module):
    def __init__(self, two_tower):
        super().__init__()
        self.user = two_tower.user

    def forward(self, uid, ucats, hist):
        return self.user(uid, ucats, hist)


def export_user_tower(two_tower, cat: Catalog, path: str):
    dummy = (torch.ones(2, dtype=torch.long), torch.ones(2, len(cat.user_cat_cards), dtype=torch.long),
             torch.ones(2, HIST_LEN, dtype=torch.long))
    names = ["uid", "ucats", "hist"]
    torch.onnx.export(_UserTower(two_tower).eval(), dummy, path, input_names=names, output_names=["emb"],
                      dynamic_axes={n: {0: "batch"} for n in names + ["emb"]}, opset_version=17, dynamo=False)
