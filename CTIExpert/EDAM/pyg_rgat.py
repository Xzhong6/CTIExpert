# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Any

# 仅使用官方 RGATConv，不引入任何“退化/替代”实现
from torch_geometric.nn import RGATConv


class RGAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        n_layers: int = 2,
        n_heads: int = 3,
        dropout: float = 0.2,
        rgatconv_kwargs: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        assert n_layers >= 1, "n_layers must be >= 1"
        assert num_relations > 0, "num_relations must be > 0"

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(out_channels)
        self.num_relations = int(num_relations)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)
        conv_kwargs = dict() if rgatconv_kwargs is None else dict(rgatconv_kwargs)
        self.convs = nn.ModuleList()
        # 第一层：in -> hidden
        self.convs.append(
            RGATConv(
                in_channels=self.in_channels,
                out_channels=self.hidden_channels,
                num_relations=self.num_relations,
                heads=self.n_heads,
                **conv_kwargs
            )
        )
        # 中间层：hidden -> hidden
        for _ in range(self.n_layers - 1):
            self.convs.append(
                RGATConv(
                    in_channels=self.hidden_channels,
                    out_channels=self.hidden_channels,
                    num_relations=self.num_relations,
                    heads=self.n_heads,
                    **conv_kwargs
                )
            )

        # 末尾线性层：hidden -> out
        self.lin_out = nn.Linear(self.hidden_channels, self.out_channels)
        # Dropout 模块
        self.drop = nn.Dropout(self.dropout)
        # 参数初始化（简洁稳健）
        nn.init.xavier_uniform_(self.lin_out.weight)
        if self.lin_out.bias is not None:
            nn.init.zeros_(self.lin_out.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        """
        :param x:          [N, in_channels]  节点特征
        :param edge_index: [2, E]            边索引（COO格式）
        :param edge_type:  [E]               每条边的关系类型（int）
        :return:           [N, out_channels] 节点输出
        """
        h = x
        for conv in self.convs:
            # RGATConv 的输出维度是 [N, hidden_channels * heads] 或聚合后 [N, hidden_channels]
            # 官方 RGATConv 默认 already concat=False，输出维度 hidden_channels
            h = conv(h, edge_index, edge_type)  # [N, hidden_channels]
            h = F.relu_(h)
            h = self.drop(h)
        out = self.lin_out(h)  # [N, out_channels]
        return out
