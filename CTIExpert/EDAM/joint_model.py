# -*- coding: utf-8 -*-
"""
joint_model.py

BERT + BiLSTM + GRU + Token Self-Attention + CRF (NER)
  →（训练）NER 用金标签算 loss；RE 用 **金实体** 构建监督（若提供），从而保证可学
  →（测试）先从 CRF 得到预测实体 → **向量相似对齐到知识库 key（>= 阈值才命中）**
     → 构图做 GAT 知识增强（门控残差） → 关系分类（pair-aware 句子注意力）

【重要改动】
1) 将RGAT替换为GAT
2) 保留BERT-BiLSTM-GRU-CRF结构
3) 保留完整的知识增强模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from transformers import AutoModel
from torchcrf import CRF
from torch_geometric.nn import GATConv

from train_utils import ID2ENTITY_LABEL, ENTITY_LABEL2ID, normalize_name, RELATION_LABEL2ID


class JointEntityRelationWithRGAT(nn.Module):
    def __init__(
        self,
        num_entity_labels: int = 5,
        num_relation_labels: int = 5,
        hidden_size: int = 768,
        num_relations: int = 5,
        rgat_n_layers: int = 2,
        rgat_n_heads: int = 1,
        bert_model_name: str = "BertModels/SecureBERT",
        knowledge_dict: Optional[Dict] = None,
        relation_label2id: Optional[Dict] = None,
        tokenizer=None,
        max_length: int = 16,
        relation_class_weights=None,
        # 知识增强
        use_knowledge: bool = True,
        knowledge_alpha: float = 0.35,
        knowledge_max_neighbors: int = 6,
        knowledge_reverse_edges: bool = True,
        # KG key 相似度阈值（仅向量策略）
        knowledge_kkey_threshold: float = 0.80,
    ):
        super().__init__()
        # ===== 文本编码 =====
        self.bert = AutoModel.from_pretrained(bert_model_name)
        self.layer_weights = nn.Parameter(torch.ones(4))  # 融合最后4层

        # ===== 序列建模：BiLSTM + GRU =====
        self.bilstm = nn.LSTM(
            hidden_size, hidden_size // 2, batch_first=True, bidirectional=True, dropout=0.3
        )
        
        # GRU层
        self.gru = nn.GRU(
            hidden_size, hidden_size, batch_first=True, bidirectional=False, dropout=0.2
        )
        
        self.token_attention = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=1, batch_first=True
        )

        # ===== NER =====
        self.hidden2tag = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_entity_labels),
        )
        self.crf = CRF(num_entity_labels, batch_first=True)

        # ===== GAT（知识增强）=====
        # 将RGAT替换为GAT
        self.gat_layers = nn.ModuleList()
        for i in range(rgat_n_layers):
            in_channels = hidden_size if i == 0 else hidden_size
            self.gat_layers.append(
                GATConv(
                    in_channels=in_channels,
                    out_channels=hidden_size // rgat_n_heads,
                    heads=rgat_n_heads,
                    dropout=0.2,
                    concat=True
                )
            )
        
        # 门控
        self.knowledge_gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid(),
        )
        # 让 gate 初期别太小，可选偏置初始化（≈0.73）
        try:
            nn.init.constant_(self.knowledge_gate[2].bias, 1.0)
        except Exception:
            pass
        # 对 GAT 输出做 LayerNorm（稳定尺度）
        self.kg_use_layernorm = True

        # ===== 关系分类 =====
        self.relation_classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_relation_labels),
        )
        self.pair_w = nn.Linear(hidden_size, hidden_size)
        self.token_w = nn.Linear(hidden_size, hidden_size)
        self.attn_v = nn.Linear(hidden_size, 1, bias=False)

        # ===== 资源/配置 =====
        self.knowledge_dict = knowledge_dict or {}
        self.relation_label2id = relation_label2id or RELATION_LABEL2ID
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

        self.use_knowledge = bool(use_knowledge) and len(self.knowledge_dict) > 0
        self.knowledge_alpha = float(knowledge_alpha)
        self.knowledge_max_neighbors = int(knowledge_max_neighbors)
        self.knowledge_reverse_edges = bool(knowledge_reverse_edges)
        self.kkey_threshold = float(knowledge_kkey_threshold)

        self.ce_loss = nn.CrossEntropyLoss(weight=relation_class_weights) if relation_class_weights is not None else nn.CrossEntropyLoss()

        # ===== KG key 的缓存结构 =====
        # 原始 key（用户知识文件中的键）
        self._kg_orig_keys: List[str] = list(self.knowledge_dict.keys())
        # 预编码后的 key 向量（延迟构建）
        self._kg_key_vecs: Optional[torch.Tensor] = None
        # 单个知识节点名字到向量的缓存（避免重复编码）
        self._kg_vec_cache: Dict[str, torch.Tensor] = {}

    # ----------------------------------------------------------------------
    # 编码器：把名称编码为向量（与句内实体同域）
    # ----------------------------------------------------------------------
    @torch.no_grad()
    def _encode_name_vector(self, name: str, device) -> torch.Tensor:
        """
        用与模型相同的 BERT+BiLSTM+GRU 编码一个短文本名称，返回 [H]。
        内部带缓存（_kg_vec_cache），既可用于 KG key 也可用于实体名。
        """
        if not name:
            # 返回一个小的零向量（避免 None）
            return torch.zeros(self.bilstm.hidden_size * 2, device=device)

        if name in self._kg_vec_cache:
            v = self._kg_vec_cache[name]
            return v.to(device) if v.device != device else v

        encoded = self.tokenizer(
            name, padding='max_length', max_length=self.max_length,
            truncation=True, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        token_embed = torch.stack(outputs.hidden_states[-4:], dim=0).mean(0)  # [1, L, H]
        
        # BiLSTM + GRU 编码
        lstm_out, _ = self.bilstm(token_embed)  # [1, L, H]
        gru_out, _ = self.gru(lstm_out)         # [1, L, H]
        
        vec = gru_out[0].mean(dim=0)            # [H]
        # 缓存
        self._kg_vec_cache[name] = vec.detach()
        return vec

    def _maybe_build_kkey_matrix(self, device):
        """
        首次需要时，把所有 KG key（knowledge_dict 的键）编码为向量矩阵，shape: [K, H]
        之后重复使用，避免大量重复编码。
        """
        if self._kg_key_vecs is not None or len(self._kg_orig_keys) == 0:
            return
        with torch.no_grad():
            key_vecs = []
            for key in self._kg_orig_keys:
                key_vecs.append(self._encode_name_vector(key, device))
            self._kg_key_vecs = torch.stack(key_vecs, dim=0)  # [K, H]

    # ----------------------------------------------------------------------
    # 仅用"向量相似度"的 KG key 检索逻辑
    # ----------------------------------------------------------------------
    def _match_to_kkey_by_vector(self, raw_name: str, device) -> Optional[str]:
        """
        逻辑：对 raw_name 编码为向量 → 与 KG key 向量矩阵做 cosine 相似度 → 取最大者
        若最大相似 < self.kkey_threshold，则返回 None（未命中）
        """
        if not raw_name:
            return None
        self._maybe_build_kkey_matrix(device)
        if self._kg_key_vecs is None:  # 没有知识库
            return None

        with torch.no_grad():
            q = self._encode_name_vector(raw_name, device)       # [H]
            sims = F.cosine_similarity(q.unsqueeze(0), self._kg_key_vecs, dim=1)  # [K]
            best_idx = int(torch.argmax(sims).item())
            best_sim = float(sims[best_idx].item())
            if best_sim >= self.kkey_threshold:
                return self._kg_orig_keys[best_idx]
        return None

    # ----------------------------------------------------------------------
    # 依据"向量命中"的 key 为句内实体构建邻居映射
    # ----------------------------------------------------------------------
    def _build_neighbor_map(self, entity_names: List[str]) -> Dict[str, List[Tuple[str, str]]]:
        """
        输入：句内实体名称列表（预测或金），逐个与 KG key 以"向量相似度"匹配；
             若最高相似 < 阈值，则认定为未命中。
        输出：{原实体名: [(target_name, relation_type), ...], ...}
        """
        neighbor_map: Dict[str, List[Tuple[str, str]]] = {}
        device = next(self.parameters()).device
        for name in entity_names:
            kkey = self._match_to_kkey_by_vector(name, device)  # ★ 仅向量相似度
            if not kkey:
                continue
            edges = [(e["target"], e["relation"]) for e in self.knowledge_dict.get(kkey, {}).get("edges", [])]
            if edges:
                # Top-K（Jaccard word-set，相对 name 做轻微排序，控制图规模）
                base = set(normalize_name(name).split())
                scored = []
                for tgt, rel in edges:
                    s2 = set(normalize_name(tgt).split())
                    jacc = len(base & s2) / max(1, len(base | s2))
                    scored.append((jacc, tgt, rel))
                scored.sort(key=lambda x: x[0], reverse=True)
                if self.knowledge_max_neighbors > 0:
                    scored = scored[: self.knowledge_max_neighbors]
                neighbor_map[name] = [(t, r) for _, t, r in scored]
        return neighbor_map

    # ----------------------------------------------------------------------
    # 知识增强：构图 + GAT + 门控残差，并统计"体检指标"
    # ----------------------------------------------------------------------
    def _knowledge_enhance(self, entity_names: List[str], entity_vecs: torch.Tensor, device) -> tuple:
        """
        返回：
          enhanced_vecs: Tensor [N, H]
          stats: dict {
            'coverage': float,   # 有邻居的实体 / N
            'gate_mean': float, 'gate_p25': float, 'gate_p50': float, 'gate_p75': float,
            'scale_ratio': float # mean(||gat_entity||) / mean(||entity_vecs||)
          }
        """
        N = max(1, entity_vecs.size(0))
        stats = {
            "coverage": 0.0, "gate_mean": 0.0, "gate_p25": 0.0,
            "gate_p50": 0.0, "gate_p75": 0.0, "scale_ratio": 0.0
        }

        # gate 统计（无论是否命中知识）
        gate = self.knowledge_gate(entity_vecs)  # [N,1]
        with torch.no_grad():
            g = gate.squeeze(-1).detach()
            stats["gate_mean"] = float(g.mean().item())
            try:
                q = torch.tensor([0.25, 0.5, 0.75], device=g.device)
                quants = torch.quantile(g, q)
                stats["gate_p25"] = float(quants[0].item())
                stats["gate_p50"] = float(quants[1].item())
                stats["gate_p75"] = float(quants[2].item())
            except Exception:
                pass
        if not self.use_knowledge:
            return entity_vecs, stats

        neighbor_map = self._build_neighbor_map(entity_names)
        stats["coverage"] = float(len(neighbor_map) / float(N))
        if not neighbor_map:
            return entity_vecs, stats

        name2idx = {n: i for i, n in enumerate(entity_names)}

        # 新增节点（知识邻居）编码
        new_names: List[str] = []
        new_vecs: List[torch.Tensor] = []
        for _, pairs in neighbor_map.items():
            for tgt, _ in pairs:
                if tgt not in name2idx and tgt not in new_names:
                    new_names.append(tgt)
                    new_vecs.append(self._encode_name_vector(tgt, device))

        all_names = list(entity_names) + list(new_names)
        if new_vecs:
            extra = torch.stack([v.to(device) for v in new_vecs], dim=0)
            all_vecs = torch.cat([entity_vecs, extra], dim=0)
        else:
            all_vecs = entity_vecs
        all_name2idx = {n: i for i, n in enumerate(all_names)}

        # 组图（支持反向边）
        edge_src, edge_dst = [], []
        for src_name, pairs in neighbor_map.items():
            s = all_name2idx[src_name]
            for tgt, rel in pairs:
                if tgt in all_name2idx:
                    t = all_name2idx[tgt]
                    edge_src.append(s)
                    edge_dst.append(t)
                    if self.knowledge_reverse_edges:
                        edge_src.append(t)
                        edge_dst.append(s)

        if not edge_src:
            return entity_vecs, stats

        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)

        # GAT前向传播（替换RGAT）
        gat_out = all_vecs
        for gat_layer in self.gat_layers:
            gat_out = F.elu(gat_layer(gat_out, edge_index))
            gat_out = F.dropout(gat_out, p=0.2, training=self.training)
        
        gat_entity = gat_out[:len(entity_names)]  # 仅句内实体

        if getattr(self, "kg_use_layernorm", True):
            gat_entity = torch.nn.functional.layer_norm(gat_entity, gat_entity.shape[-1:])

        with torch.no_grad():
            num = torch.norm(gat_entity, dim=-1).mean()
            den = torch.norm(entity_vecs, dim=-1).mean().clamp_min(1e-8)
            stats["scale_ratio"] = float((num / den).item())

        enhanced = entity_vecs + self.knowledge_alpha * gate * gat_entity
        return enhanced, stats

    # ----------------------------------------------------------------------
    # span → 名称；spans → BIO 标签（仅测试时同步标签可用）
    # ----------------------------------------------------------------------
    def _decode_names_from_spans(self, input_ids_i, spans, valid_len: int) -> List[str]:
        if self.tokenizer is None or spans is None:
            return []
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids_i[:valid_len])
        names = []
        for s, e in spans:
            s = max(0, min(int(s), valid_len))
            e = max(0, min(int(e), valid_len))
            if s < e:
                names.append(self.tokenizer.convert_tokens_to_string(tokens[s:e]).strip())
            else:
                names.append("")
        return names

    def decode_spans_from_tags(self, tag_seqs, mask):
        """
        用"标签文本"判断 B-/I-，不依赖 ID 规律；输出半开区间 (start,end)
        """
        spans_batch = []
        for tags, m in zip(tag_seqs, mask):
            valid_idx = [i for i, v in enumerate(m.tolist()) if v]
            spans = []
            start = None
            cur_type = None
            for i in valid_idx:
                tid = tags[i] if i < len(tags) else 0
                label = ID2ENTITY_LABEL.get(int(tid), "O")
                if label.startswith("B-"):
                    if start is not None:
                        spans.append((start, i))
                    start = i
                    cur_type = label[2:]
                elif label.startswith("I-") and start is not None and label[2:] == cur_type:
                    pass
                else:
                    if start is not None:
                        spans.append((start, i))
                        start = None
                        cur_type = None
            if start is not None:
                last = valid_idx[-1] + 1 if valid_idx else 0
                spans.append((start, last))
            spans_batch.append(spans)
        return spans_batch

    # ----------------------------------------------------------------------
    # 前向
    # ----------------------------------------------------------------------
    def forward(
        self,
        input_ids,
        attention_mask,
        entity_labels=None,            # 训练时的金标签（NER loss）
        entity_spans_batch=None,       # 训练时的"金实体 spans"（RE 使用）；测试阶段通常为 None
        pyg_graph=None,
        entity_names_batch=None,       # 训练时可提供"金实体 name"（RE 使用）
        relations_batch=None,          # 训练时的"金关系"（RE loss）
        lambda_rel: float = 1.0,       # RE Loss 权重
        relation_label2id: Optional[Dict] = None
    ):
        """
        返回：
          total_loss, emissions, predicted_tags, relation_logits_batch,
          None, None, None, kg_debug
        relation_logits_batch: list[ list[((h,t), logits)] ]  —— 每个 batch 样本一个列表
        """
        # 1) 文本编码 + 融合最后四层
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        stacked = torch.stack(outputs.hidden_states[-4:], dim=0)    # [4, B, L, H]
        weights = torch.softmax(self.layer_weights, dim=0)          # [4]
        token_embeddings = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)  # [B, L, H]

        # 2) BiLSTM + GRU + token-level self-attn
        lstm_out, _ = self.bilstm(token_embeddings)
        gru_out, _ = self.gru(lstm_out)  # GRU层
        attn_out, _ = self.token_attention(gru_out, gru_out, gru_out, key_padding_mask=~attention_mask.bool())
        gru_out = attn_out  # [B, L, H]

        # 3) NER：CRF
        emissions = self.hidden2tag(gru_out)  # [B, L, C]
        mask = attention_mask.bool()
        loss_ner = -self.crf(emissions, entity_labels, mask=mask) if entity_labels is not None else None
        predicted_tags = self.crf.decode(emissions, mask=mask)

        # 4) 若未提供 spans（测试阶段），从 CRF 解码得到预测 spans
        if entity_spans_batch is None:
            entity_spans_batch = self.decode_spans_from_tags(predicted_tags, mask)

        batch_size = input_ids.size(0)
        relation_logits_batch: List[List[Tuple[Tuple[int, int], torch.Tensor]]] = []

        total_loss_rel = 0.0
        total_num_rels = 0

        # ——"KG 体检指标"的汇总（按 batch 求均值后返回）
        kg_cov_list, kg_gate_mean_list, kg_gate_p25_list = [], [], []
        kg_gate_p50_list, kg_gate_p75_list, kg_scale_ratio_list = [], [], []

        for i in range(batch_size):
            token_vecs = gru_out[i]             # [L, H]
            seq_mask = attention_mask[i].bool()  # [L]
            spans = entity_spans_batch[i]

            if not spans:
                relation_logits_batch.append([])
                # 也统计一下 gate（用占位向量），保证训练时有统计输出
                ent_dummy = token_vecs[:1]
                _, kg_stats = self._knowledge_enhance([""], ent_dummy, device=token_vecs.device)
                kg_cov_list.append(kg_stats["coverage"])
                kg_gate_mean_list.append(kg_stats["gate_mean"])
                kg_gate_p25_list.append(kg_stats["gate_p25"])
                kg_gate_p50_list.append(kg_stats["gate_p50"])
                kg_gate_p75_list.append(kg_stats["gate_p75"])
                kg_scale_ratio_list.append(kg_stats["scale_ratio"])
                continue

            valid_idx = seq_mask.nonzero(as_tuple=False).squeeze(-1)
            valid_len = int(valid_idx.numel()) if valid_idx.numel() > 0 else token_vecs.size(0)

            # 实体池化（span 平均）
            pooled = []
            for (s, e) in spans:
                s0 = max(0, int(s)); e0 = max(0, int(e))
                s0 = min(s0, token_vecs.size(0)); e0 = min(e0, token_vecs.size(0))
                seg = token_vecs[s0:e0] if s0 < e0 else token_vecs[:1]
                seg_mask = seq_mask[s0:e0] if s0 < e0 else seq_mask[:1]
                pooled.append(seg[seg_mask].mean(dim=0) if seg_mask.any() else seg.mean(dim=0))
            entity_vecs = torch.stack(pooled, dim=0)  # [N, H]

            # 实体名称（训练：可用金；测试：预测 span 反解）
            if entity_names_batch is None or len(entity_names_batch) <= i or entity_names_batch[i] is None:
                input_ids_i = input_ids[i]
                entity_names = self._decode_names_from_spans(input_ids_i, spans, valid_len)
            else:
                entity_names = entity_names_batch[i]

            # 5) 知识增强（向量相似对齐 KG key → 构图 GAT → 门控残差）
            enhanced_vecs, kg_stats = self._knowledge_enhance(entity_names, entity_vecs, device=entity_vecs.device)

            # 收集体检统计
            kg_cov_list.append(kg_stats["coverage"])
            kg_gate_mean_list.append(kg_stats["gate_mean"])
            kg_gate_p25_list.append(kg_stats["gate_p25"])
            kg_gate_p50_list.append(kg_stats["gate_p50"])
            kg_gate_p75_list.append(kg_stats["gate_p75"])
            kg_scale_ratio_list.append(kg_stats["scale_ratio"])

            # 6) 关系预测
            rel_preds = []
            rel_targets = []
            rel_logits_accum = []

            # 训练时：若提供 gold 关系和 gold 实体名，则用 name->index 来构造监督
            gold_rel_dict = {}
            if relations_batch is not None and len(relations_batch) > i and relation_label2id:
                name2idx = {name: idx for idx, name in enumerate(entity_names)}
                for rel in relations_batch[i]:
                    h_name, t_name, rel_type = rel['head'], rel['tail'], rel['type']
                    if h_name in name2idx and t_name in name2idx:
                        gold_rel_dict[(name2idx[h_name], name2idx[t_name])] = relation_label2id.get(rel_type, 0)

            proj_tokens = self.token_w(token_vecs)
            valid_idx2 = seq_mask.nonzero(as_tuple=False).squeeze(-1)

            N = len(enhanced_vecs)
            for h in range(N):
                for t in range(N):
                    if h == t:
                        continue
                    h_vec = enhanced_vecs[h]
                    t_vec = enhanced_vecs[t]

                    # pair-aware 句子注意力
                    pair_q = self.pair_w(h_vec + t_vec)
                    scores = self.attn_v(torch.tanh(proj_tokens + pair_q.unsqueeze(0))).squeeze(-1)  # [L]

                    if valid_idx2.numel() > 0:
                        valid_scores = scores[valid_idx2]
                        alpha_valid = torch.softmax(valid_scores, dim=0)
                        alpha = torch.zeros_like(scores)
                        alpha = alpha.index_copy(0, valid_idx2, alpha_valid)
                    else:
                        alpha = torch.softmax(scores, dim=0)

                    sent_attn = (alpha.unsqueeze(-1) * token_vecs).sum(dim=0)  # [H]
                    pair_vec = torch.cat([h_vec, t_vec, sent_attn], dim=-1)
                    logits = self.relation_classifier(pair_vec)

                    rel_preds.append(((h, t), logits))
                    if relations_batch is not None:
                        gold = gold_rel_dict.get((h, t), 0)
                        rel_targets.append(gold)
                        rel_logits_accum.append(logits.unsqueeze(0))

            relation_logits_batch.append(rel_preds)

            if rel_logits_accum:
                rel_logits_accum = torch.cat(rel_logits_accum, dim=0)
                rel_targets = torch.tensor(rel_targets, device=rel_logits_accum.device)
                loss_rel = self.ce_loss(rel_logits_accum, rel_targets)
                total_loss_rel += loss_rel
                total_num_rels += 1

        total_loss = loss_ner if loss_ner is not None else torch.tensor(0.0, device=emissions.device)
        if total_num_rels > 0 and lambda_rel > 0:
            total_loss = total_loss + lambda_rel * (total_loss_rel / max(total_num_rels, 1))

        # 批均值体检指标
        kg_debug = None
        try:
            import numpy as np
            if kg_cov_list:
                kg_debug = {
                    "coverage": float(np.mean(kg_cov_list)),
                    "gate_mean": float(np.mean(kg_gate_mean_list)),
                    "gate_p25": float(np.mean(kg_gate_p25_list)),
                    "gate_p50": float(np.mean(kg_gate_p50_list)),
                    "gate_p75": float(np.mean(kg_gate_p75_list)),
                    "scale_ratio": float(np.mean(kg_scale_ratio_list)),
                }
        except Exception:
            kg_debug = None

        return total_loss, emissions, predicted_tags, relation_logits_batch, None, None, None, kg_debug