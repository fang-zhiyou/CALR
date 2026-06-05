import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class CostSensitiveRegularizationLoss(nn.Module):
    """
    代价敏感正则化损失 = 标准损失 + λ * 代价正则项
    """
    def __init__(self, cost_matrix, lambda_reg=0.1):
        super(CostSensitiveRegularizationLoss, self).__init__()
        self.cost_matrix = cost_matrix
        self.lambda_reg = lambda_reg

    def forward(self, pred, target):
        # 1. 标准损失（交叉熵）
        base_loss = F.cross_entropy(pred, target, reduction='mean')

        # 2. 代价正则项：鼓励预测接近真实类别的代价最小化
        probs = F.softmax(pred, dim=1)  # [batch_size, num_classes]

        # 获取每个样本的代价向量
        cost_vector = self.cost_matrix[target]  # [batch_size, num_classes]

        # 计算期望代价：E[cost] = sum(prob * cost)
        expected_cost = (probs * cost_vector).sum(dim=1)  # [batch_size]
        cost_regularizer = expected_cost.mean()
        # 3. 总损失
        total_loss = base_loss + self.lambda_reg * cost_regularizer

        return total_loss


class FocalLoss(nn.Module):
    def __init__(self, num_classes, alpha=1.0, gamma=2, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, outputs, targets):
        ce_loss = F.cross_entropy(outputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "none":
            return focal_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            raise ValueError(f"Invalid reduction method: {self.reduction}. Please use 'mean' or 'sum'.")


class LDAMLoss(nn.Module):
    def __init__(self, cls_num_list, max_m=0.5, weight=None, s=30):
        """
        cls_num_list: 每个类别的样本数，例如 [5000, 2000, 300, 50]
        max_m: 最大 margin
        weight: 类别权重，可用于 DRW
        s: logits 的缩放系数
        """
        super().__init__()
        cls_num_list = np.array(cls_num_list)
        # 论文中的核心：少数类分配更大的 margin
        # m_j ∝ 1 / n_j^(1/4)
        m_list = 1.0 / np.power(cls_num_list, 0.25)
        # 归一化到最大值为 max_m
        m_list = m_list * (max_m / np.max(m_list))
        self.m_list = torch.tensor(m_list, dtype=torch.float32)
        self.s = s
        self.weight = weight

    def forward(self, x, target):
        """
        x: logits, shape [B, C]
        target: shape [B]
        """
        device = x.device
        m_list = self.m_list.to(device)

        # 取出每个样本对应真实类别的 margin
        batch_m = m_list[target]   # [B]

        # 构造 one-hot 掩码，标记真实类别位置
        index = torch.zeros_like(x, dtype=torch.bool)
        index.scatter_(1, target.view(-1, 1), True)

        # 只对真实类别 logit 减去 margin
        x_m = x.clone()
        x_m[index] -= batch_m

        # 再乘以缩放系数 s，然后做交叉熵
        return F.cross_entropy(self.s * x_m, target, weight=self.weight)


class LogitAdjustedCELoss(nn.Module):
    """
    Logit Adjustment for imbalanced multi-class classification. 2021

    logits: [B, C]
    targets: [B]
    cls_num_list: 每个类别的样本数，例如 [1000, 500, 80, 30, 10]
    tau: 调整强度，常用 0.5 ~ 2.0
    """
    def __init__(self, cls_num_list, tau=1.0):
        super().__init__()
        cls_num = cls_num_list.detach().clone()
        prior = cls_num / cls_num.sum()
        self.register_buffer("log_prior", torch.log(prior + 1e-12))
        self.tau = tau

    def forward(self, logits, targets):
        device = logits.device
        lp = self.log_prior.to(device)

        adjusted_logits = logits + self.tau * lp
        loss = F.cross_entropy(adjusted_logits, targets)
        return loss


class BalancedSoftmaxLoss(nn.Module):
    """
    Balanced Softmax Loss. 2020

    logits: [B, C]
    targets: [B]
    cls_num_list: 每类样本数
    """
    def __init__(self, cls_num_list):
        super().__init__()
        cls_num = cls_num_list.detach().clone()
        self.register_buffer("log_cls_num", torch.log(cls_num + 1e-12))

    def forward(self, logits, targets):
        device = logits.device
        tmp = self.log_cls_num.to(device)
        adjusted_logits = logits + tmp
        return F.cross_entropy(adjusted_logits, targets)


class IMMAXLoss(nn.Module):
    """
        IMMAXLOSS 2025
    """
    def __init__(self, class_counts, scale=1.0):
        super().__init__()

        counts = class_counts.detach().clone()
        # 论文理论建议的简化形式：rho_k ∝ m_k^(1/3)
        rho = counts.clamp_min(1e-12).pow(1.0 / 3.0)
        # 归一化，避免 rho 整体过大或过小
        rho = rho / rho.mean()
        rho = rho * scale
        self.register_buffer("rho", rho)

    def forward(self, logits, targets):
        device = logits.device
        tmp = self.rho.to(device)

        rho_y = tmp[targets]              # [B]
        logits_scaled = logits / rho_y[:, None]  # [B, C]
        loss = F.cross_entropy(logits_scaled, targets, reduction="mean")
        return loss

