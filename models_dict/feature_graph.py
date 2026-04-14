import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FeatureGraphModule(nn.Module):
    """
    将平铺特征 (B, N*D) 下沉为节点 (B, N, D)，并用可学习邻接 + 单层 GCN 做消息传递。
    输出：节点嵌入矩阵 (B, N, D)
    """

    def __init__(self, num_nodes: int, node_dim: int, hidden_dim: Optional[int] = None, residual: bool = True):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.node_dim = int(node_dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(node_dim)
        self.residual = bool(residual)

        # learnable adjacency (N, N)
        self.adj_param = nn.Parameter(torch.randn(self.num_nodes, self.num_nodes) * 0.02)

        # single-layer GCN: H' = A_hat H W
        self.weight = nn.Parameter(torch.randn(self.node_dim, self.hidden_dim) / math.sqrt(self.node_dim))
        self.bias = nn.Parameter(torch.zeros(self.hidden_dim))

        self.out_proj = nn.Identity() if self.hidden_dim == self.node_dim else nn.Linear(self.hidden_dim, self.node_dim)

    def _normalized_adj(self) -> torch.Tensor:
        # symmetric + non-negative + self-loop, then D^{-1/2} A D^{-1/2}
        A = 0.5 * (self.adj_param + self.adj_param.t())
        A = F.softplus(A)
        A = A + torch.eye(self.num_nodes, device=A.device, dtype=A.dtype)

        deg = A.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        return D_inv_sqrt @ A @ D_inv_sqrt

    def forward(self, flat_feat: torch.Tensor) -> torch.Tensor:
        """
        flat_feat: (B, N*D)
        return: (B, N, D)
        """
        B = flat_feat.size(0)
        H0 = flat_feat.view(B, self.num_nodes, self.node_dim)  # (B, N, D)

        A_hat = self._normalized_adj()  # (N, N)
        H = torch.matmul(A_hat.unsqueeze(0), H0)  # (B, N, D)
        H = torch.matmul(H, self.weight) + self.bias  # (B, N, hidden)
        H = F.relu(H)
        H = self.out_proj(H)  # (B, N, D)

        if self.residual and H.shape == H0.shape:
            H = H + H0
        return H

