import torch
import torch.nn as nn
from xgboost import XGBClassifier


class SingleAttention(nn.Module):
    def __init__(self, in_dim, num_heads, key_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, key_dim)
        self.mha = nn.MultiheadAttention(embed_dim=key_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(key_dim)
    def forward(self, x):
        """ x: (B, 256)  """
        x = x.unsqueeze(1)          # (B, 1, 256)
        x = self.proj(x)            # (B, 1, key_dim)
        attn, _ = self.mha(x, x, x) # (B, 1, key_dim)
        out = self.norm(attn + x)   # (B, 1, key_dim)
        out = out.mean(dim=1)       # (B, key_dim)
        return out

class DeepDisc(nn.Module):
    def __init__(self, input_dim=120, n_class=2, num_heads=4, key_dim=16, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.proj = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh()
        )
        if use_attention:
            self.attn = SingleAttention(in_dim=256, num_heads=num_heads, key_dim=key_dim)
            fused_dim = 256 + key_dim
        else:
            fused_dim = 256

        # Output layers
        # self.adv_layer = nn.Sequential(
        #     nn.Linear(fused_dim, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, 1)
        # )

        self.out_layer = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.Tanh(),
            nn.Linear(128, n_class)
        )

    def forward(self, x):
        """ x: (B, input_dim) """
        x = self.proj(x)   # (B, 256)
        if self.use_attention:
            attn = self.attn(x)      # (B, key_dim)
            fused = torch.cat([x, attn], dim=1)
        else:
            fused = x
        # adv = self.adv_layer(fused)
        re = self.out_layer(fused)
        return re

def create_model(g):
    model = XGBClassifier(
        objective="binary:logistic" if len(g) == 2 else "multi:softprob",
        num_class=None if len(g) == 2 else len(g),
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        gamma=0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="logloss" if len(g) == 2 else "mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )
    return model
