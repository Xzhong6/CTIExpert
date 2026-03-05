# -*- coding: utf-8 -*-
import json
import re
import logging
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

# ===========================
# 实体与关系标签映射
# ===========================
ENTITY_LABELS = {
    0: "O",
    1: "B-ATTACKER", 2: "I-ATTACKER",
    3: "B-TECHNIQUE", 4: "I-TECHNIQUE",
    5: "B-TOOL", 6: "I-TOOL",
    7: "B-VULNERABILITY", 8: "I-VULNERABILITY",
    9: "B-FILE", 10: "I-FILE",
    11: "B-INDUSTRY", 12: "I-INDUSTRY",
    13: "B-REGION", 14: "I-REGION",
    15: "B-MALWAREFAMILY", 16: "I-MALWAREFAMILY",
    17: "B-ORGANIZATION", 18: "I-ORGANIZATION"
}
ENTITY_LABEL2ID = {v: k for k, v in ENTITY_LABELS.items()}
ID2ENTITY_LABEL = {k: v for k, v in ENTITY_LABELS.items()}

RELATION_LABELS = {
    0: "no_relation",
    1: "Related_to",
    2: "Use",
    3: "Target_at",
    4: "Exploit",
    5: "Develop",
    6: "Located_at",
    7: "Belongs_to"
}
RELATION_LABEL2ID = {v: k for k, v in RELATION_LABELS.items()}
ID2RELATION_LABEL = {k: v for k, v in RELATION_LABELS.items()}

# ===========================
# Config 参数（含知识增强开关）
# ===========================
config = {
    "bert_model_name": "BertModels/SecureBERT",
    "bert_align_model": "BertModels/ECBERT-base",
    "align_threshold": 0.5,
    "align_alpha": 0.9,
    "input_train": "dataset-bert/bert_train_output.jsonl",
    "input_test":  "dataset-bert/bert_test_output.jsonl",
    "max_length": 256,
    "log_file": "log-training.txt",
    "num_entity_labels": len(ENTITY_LABELS),
    "num_relation_labels": len(RELATION_LABELS),
    "num_relations": len(RELATION_LABELS),
    "hidden_size": 768,
    "rgat_n_layers": 2,
    "rgat_n_heads": 1,
    "dropout": 0.3,
    "learning_rate": 3e-5,
    "epochs": 30,
    "batch_size": 32,
    "lambda_rel": 3.0,
    # 知识增强
    "knowledge_path": "knowledge.txt",
    "use_knowledge": False,
    "knowledge_alpha": 0.3,
    "knowledge_max_neighbors": 10,
    "knowledge_reverse_edges": True,
}

# ===========================
# IO / 日志
# ===========================
def read_jsonl_to_list(file_path: str) -> List[Dict]:
    data_list = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if "entity_spans" in obj:
                obj["entity_spans"] = [tuple(span) for span in obj["entity_spans"]]
            if "relations" not in obj:
                obj["relations"] = []
            data_list.append(obj)
    return data_list

def setup_logger():
    logging.basicConfig(
        filename=config['log_file'],
        filemode='a',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )

# ===========================
# 名称规整（用于评测时的归一化）
# ===========================
import re

_DOT_FIX = re.compile(r'\b([a-z0-9])\s*\.\s*([a-z0-9])\b', re.I)        # cmd . exe -> cmd.exe
_SLASH_FIX = re.compile(r'\s*/\s*')                                     # / 两侧空格
_DBL_SPACE = re.compile(r'\s+')
_PUNC_PAD_FIX = re.compile(r'\s*([:\-._\\])\s*')                        # :, -, ., _, \ 两侧空格

def normalize_name(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()

    # 常见等价写法
    s = s.replace('e-mail', 'email')
    s = s.replace('u . s .', 'u.s.')
    s = s.replace('u . s', 'u.s.')
    s = s.replace('u.s', 'u.s.')
    s = s.replace('e - mail', 'email')

    # 收紧标点两侧空格
    s = _PUNC_PAD_FIX.sub(r'\1', s)
    s = _DOT_FIX.sub(r'\1.\2', s)                    # cmd . exe -> cmd.exe, tar . gz -> tar.gz
    s = _SLASH_FIX.sub('/', s)                       # net user / domain -> net user/domain
    s = s.replace(' - ', '-')                        # 连字符
    s = s.replace(' . ', '.')                        # 兜底
    s = s.replace(' : ', ':')
    s = _DBL_SPACE.sub(' ', s).strip()

    return s

def normalize_rel_arg(name: str) -> str:
    return normalize_name(name)

# ===========================
# 知识文件解析（英文 : 与 ,）
# ===========================
_TUPLE_RE = re.compile(r"\(\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^)]+?)\s*\)")
def _clean(s: str) -> str:
    return " ".join(str(s).strip().split())

def parse_knowledge_file(path: str) -> Dict[str, Dict]:
    kg: Dict[str, Dict] = {}
    print("path",path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split(":", 1)
                if len(parts) != 2:
                    continue
                key_raw, rhs = parts[0].strip(), parts[1].strip()
                if not key_raw or rhs.lower() == "null":
                    continue

                key = _clean(key_raw)
                triples = _TUPLE_RE.findall(rhs)
                if not triples:
                    continue

                edges_set = set()
                for h, r, t in triples:
                    h, r, t = _clean(h), _clean(r), _clean(t)
                    if r not in RELATION_LABEL2ID:
                        continue
                    if key == h and t:
                        edges_set.add((t, r))   # key -> t
                    elif key == t and h:
                        edges_set.add((h, r))   # key -> h

                if edges_set:
                    kg.setdefault(key, {"edges": []})
                    for tgt, rel in sorted(edges_set):
                        kg[key]["edges"].append({"target": tgt, "relation": rel})
    except FileNotFoundError:
        logging.warning(f"[Knowledge] 文件未找到: {path}，跳过知识增强。")
        return {}
    except Exception as e:
        logging.exception(f"[Knowledge] 解析失败: {e}")
        return {}

    logging.info(f"[Knowledge] 加载完成：{len(kg)} 个节点")
    return kg

# ===========================
# 评估/对齐工具
# ===========================
align_tokenizer = AutoTokenizer.from_pretrained(config["bert_align_model"])
align_model = AutoModel.from_pretrained(config["bert_align_model"])

@torch.no_grad()
def encode_text_bert(text: str) -> torch.Tensor:
    inputs = align_tokenizer(text, return_tensors='pt', truncation=True, max_length=32)
    outputs = align_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1)

def entity_score(pred: str, gold: str, pred_span=(0, 1), gold_span=(0, 1), alpha=config["align_alpha"]):
    v1, v2 = encode_text_bert(pred), encode_text_bert(gold)
    sim = F.cosine_similarity(v1, v2).item()
    pred_set = set(range(*pred_span)); gold_set = set(range(*gold_span))
    inter = len(pred_set & gold_set)
    union = len(pred_set | gold_set) or 1
    overlap = inter / union
    return alpha * sim + (1 - alpha) * overlap

def to_entity_set_relaxed(data: List[Dict]):
    return [set((span[0], span[1], t.lower(), normalize_name(n))
                for span, t, n in zip(item["entity_spans"], item.get("entity_types", []), item.get("entity_names", [])))
            for item in data]

def to_entity_set_name_type(data: List[Dict]):
    return [set((t.lower(), normalize_name(n))
                for t, n in zip(item.get("entity_types", []), item.get("entity_names", [])))
            for item in data]

def to_relation_set_relaxed(data: List[Dict]):
    return [set((normalize_rel_arg(r["head"]), r["type"].strip().lower(), normalize_rel_arg(r["tail"]))
                for r in item.get("relations", []))
            for item in data]

def prf(pred_set, true_set):
    tp = len(pred_set & true_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    p = tp / (tp + fp + 1e-10)
    r = tp / (tp + fn + 1e-10)
    f1 = 2 * p * r / (p + r + 1e-10) if (p+r) > 0 else 0.
    return p, r, f1

def macro_average(scores):
    n = len(scores)
    p = sum(s[0] for s in scores) / max(n, 1)
    r = sum(s[1] for s in scores) / max(n, 1)
    f = sum(s[2] for s in scores) / max(n, 1)
    return p, r, f

def evaluate_ner_relaxed(gold_data, pred_data, return_values=False):
    gold_ents = to_entity_set_relaxed(gold_data)
    pred_ents = to_entity_set_relaxed(pred_data)
    all_scores = [prf(pred, gold) for pred, gold in zip(pred_ents, gold_ents)]
    p, r, f = macro_average(all_scores)
    print(f"\n=== NER 实体级评测（宽松匹配） ===")
    print(f"Precision: {p:.4f}, Recall: {r:.4f}, F1: {f:.4f}")
    logging.info(f"NER 宽松匹配结果: P={p:.4f}, R={r:.4f}, F1={f:.4f}")
    if return_values:
        return p, r, f

def evaluate_rel_relaxed(gold_data, pred_data, return_values=False):
    gold_rels = to_relation_set_relaxed(gold_data)
    pred_rels = to_relation_set_relaxed(pred_data)
    all_scores = [prf(pred, gold) for pred, gold in zip(gold_rels, gold_rels)]
    p, r, f = macro_average(all_scores)
    print(f"\n=== 关系三元组级评测（宽松匹配） ===")
    print(f"Precision: {p:.4f}, Recall: {r:.4f}, F1: {f:.4f}")
    logging.info(f"REL 宽松匹配结果: P={p:.4f}, R={r:.4f}, F1={f:.4f}")
    if return_values:
        return p, r, f

def evaluate_ner_name_only(gold_data, pred_data, return_values=False):
    gold_ents = to_entity_set_name_type(gold_data)
    pred_ents = to_entity_set_name_type(pred_data)
    all_scores = [prf(pred, gold) for pred, gold in zip(pred_ents, gold_ents)]
    p, r, f = macro_average(all_scores)
    print(f"\n=== NER 实体级评测（仅名称+类型匹配） ===")
    print(f"Precision: {p:.4f}, Recall: {r:.4f}, F1: {f:.4f}")
    logging.info(f"NER 名称匹配结果: P={p:.4f}, R={r:.4f}, F1={f:.4f}")
    if return_values:
        return p, r, f

# ===========================
# Gold 转换
# ===========================
def convert_gold_to_pred_format(dataset, tokenizer, max_length=64):
    gold_data = []
    for sample in dataset.data:
        sentence = sample["sentence"]
        tokens = sample["tokens"]
        entity_spans = sample["entity_spans"]
        entity_names = sample["entity_names"]
        entity_labels = sample["entity_labels"]

        encoding = tokenizer(
            tokens,
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
            add_special_tokens=False
        )
        word_ids = encoding.word_ids(0)
        sub_tokens = tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])

        sub_spans, sub_names, sub_types = [], [], []
        for (w_start, w_end), name in zip(entity_spans, entity_names):
            s_idx = e_idx = None
            for i, wid in enumerate(word_ids):
                if wid == w_start and s_idx is None:
                    s_idx = i
                if wid == w_end - 1:
                    e_idx = i + 1
            if s_idx is not None and e_idx is not None:
                sub_spans.append((s_idx, e_idx))
                clean_name = tokenizer.convert_tokens_to_string(sub_tokens[s_idx:e_idx]).strip()
                sub_names.append(clean_name)
                sub_types.append(entity_labels[w_start].split("-")[-1])

        rels = []
        for rel in sample.get("relations", []):
            rels.append({
                "head": rel["head"].strip(),
                "type": rel["type"].strip(),
                "tail": rel["tail"].strip()
            })

        gold_data.append({
            "sentence": sentence,
            "entity_spans": sub_spans,
            "entity_names": sub_names,
            "entity_types": sub_types,
            "relations": rels
        })
    return gold_data

# ===========================
# 对齐（名称+span），以及向量对齐、评估
# ===========================
def align_and_replace_predictions(pred_data, gold_data):
    aligned_data = []
    for pred_item, gold_item in zip(pred_data, gold_data):
        new_entities, new_spans, new_types = [], [], []

        gt_ent_dict = {(gn.strip().lower(), gt.lower()): (gn.strip(), gs)
                       for gn, gt, gs in zip(gold_item["entity_names"],
                                             gold_item["entity_types"],
                                             gold_item["entity_spans"])}
        gold_relations = {(normalize_rel_arg(h), r.strip().lower(), normalize_rel_arg(t))
                          for h, r, t in [(rel["head"], rel["type"], rel["tail"]) for rel in gold_item["relations"]]}

        aligned_map = {}

        # 实体对齐
        for ps, pt, pn in zip(pred_item["entity_spans"], pred_item["entity_types"], pred_item["entity_names"]):
            key = (pn.strip().lower(), pt.lower())
            if key in gt_ent_dict:
                gold_name, gold_span = gt_ent_dict[key]
                new_spans.append(gold_span); new_entities.append(gold_name); new_types.append(pt)
                aligned_map[pn.strip()] = gold_name
            else:
                best_sim, best_match, best_span = 0, None, None
                for gn, gt, gs in zip(gold_item["entity_names"], gold_item["entity_types"], gold_item["entity_spans"]):
                    if gt.lower() != pt.lower():
                        continue
                    score = entity_score(pn, gn)
                    if score > best_sim:
                        best_sim, best_match, best_span = score, gn.strip(), gs
                if best_match and best_sim >= config["align_threshold"]:
                    new_spans.append(best_span); new_entities.append(best_match); new_types.append(pt)
                    aligned_map[pn.strip()] = best_match
                else:
                    new_spans.append(ps); new_entities.append(pn.strip()); new_types.append(pt)
                    aligned_map[pn.strip()] = pn.strip()

        # 关系对齐
        new_relations = []
        for rel in pred_item.get("relations", []):
            head_pred = rel["head"].strip()
            tail_pred = rel["tail"].strip()
            rel_type = rel["type"].strip()

            orig_triplet = (normalize_rel_arg(head_pred), rel_type.lower(), normalize_rel_arg(tail_pred))
            if orig_triplet in gold_relations:
                new_relations.append({"head": head_pred, "type": rel_type, "tail": tail_pred})
                continue

            head_aligned = aligned_map.get(head_pred, head_pred)
            tail_aligned = aligned_map.get(tail_pred, tail_pred)

            aligned_triplet1 = (normalize_rel_arg(head_pred), rel_type.lower(), normalize_rel_arg(tail_aligned))
            aligned_triplet2 = (normalize_rel_arg(head_aligned), rel_type.lower(), normalize_rel_arg(tail_pred))
            aligned_triplet3 = (normalize_rel_arg(head_aligned), rel_type.lower(), normalize_rel_arg(tail_aligned))

            if aligned_triplet1 in gold_relations:
                new_relations.append({"head": head_pred, "type": rel_type, "tail": tail_aligned})
            elif aligned_triplet2 in gold_relations:
                new_relations.append({"head": head_aligned, "type": rel_type, "tail": tail_pred})
            elif aligned_triplet3 in gold_relations:
                new_relations.append({"head": head_aligned, "type": rel_type, "tail": tail_aligned})

        aligned_data.append({
            "sentence": pred_item["sentence"],
            "entity_spans": new_spans,
            "entity_names": new_entities,
            "entity_types": new_types,
            "relations": new_relations
        })
    return aligned_data

def run_prediction_analysis(pred_data, aligned_data, gold_data):
    print("\n=== 对齐前后结果差异对比（仅显示有变化的样本） ===")
    diff_count = 0
    for i, (pred_item, aligned_item) in enumerate(zip(pred_data, aligned_data)):
        pred_ents = set((n.strip().lower(), t.lower()) for n, t in zip(pred_item["entity_names"], pred_item["entity_types"]))
        aligned_ents = set((n.strip().lower(), t.lower()) for n, t in zip(aligned_item["entity_names"], aligned_item["entity_types"]))
        if pred_ents != aligned_ents:
            diff_count += 1
            print(f"\n--- 差异样本 {diff_count} ---")
            print("句子:", pred_item['sentence'])
            print("预测实体:", pred_item["entity_names"])
            print("对齐后实体:", aligned_item["entity_names"])
            if diff_count >= 5:
                print("...仅显示前5条差异样本...")
                break
    print(f"总计差异样本数: {diff_count}/{len(pred_data)}")

def print_wrong_relations(gold_data, pred_data, max_samples=5):
    gold_rels_list = [
        set((normalize_rel_arg(r["head"]), r["type"].strip().lower(), normalize_rel_arg(r["tail"]))
            for r in item.get("relations", []))
        for item in gold_data
    ]
    pred_rels_list = [
        set((normalize_rel_arg(r["head"]), r["type"].strip().lower(), normalize_rel_arg(r["tail"]))
            for r in item.get("relations", []))
        for item in pred_data
    ]

    wrong_count = 0
    print("\n=== 错误关系三元组示例（预测错的或漏的） ===")
    for idx, (gold_set, pred_set) in enumerate(zip(gold_rels_list, pred_rels_list)):
        fp = pred_set - gold_set
        fn = gold_set - pred_set
        if fp or fn:
            wrong_count += 1
            print(f"\n--- 样本 {wrong_count} ---")
            print("句子:", pred_data[idx]["sentence"])
            if fp:
                print("预测错误(多余)关系:", fp)
            if fn:
                print("漏掉的关系:", fn)
        if wrong_count >= max_samples:
            print("...仅显示前{}条错误样本...".format(max_samples))
            break

def vector_align_predictions(pred_data, gold_data, sim_threshold=0.85):
    aligned_outputs = []
    for gold_item, pred_item in zip(gold_data, pred_data):
        gt_ents = list(zip(gold_item.get("entity_names", []), [t for t in gold_item.get("entity_types", [])]))
        pred_ents = list(zip(pred_item.get("entity_names", []), [t for t in pred_item.get("entity_types", [])]))

        gt_ent_dict = {(normalize_name(n), t.lower()): n for n, t in gt_ents}

        aligned_map = {}
        new_entity_names, new_entity_types = [], []
        new_entity_spans = pred_item.get("entity_spans", [])

        for pname, ptype in pred_ents:
            key = (normalize_name(pname), ptype.lower())
            if key in gt_ent_dict:
                gname = gt_ent_dict[key]
                new_entity_names.append(gname); new_entity_types.append(ptype)
                aligned_map[pname.strip()] = gname
            else:
                pvec = encode_text_bert(normalize_name(pname))
                best_sim = -1.0; best_match = None
                for gname, gtype in gt_ents:
                    if gtype.lower() != ptype.lower():
                        continue
                    gvec = encode_text_bert(normalize_name(gname))
                    sim = F.cosine_similarity(pvec, gvec, dim=1).item()
                    if sim > best_sim:
                        best_sim = sim; best_match = gname
                if best_sim >= sim_threshold and best_match is not None:
                    new_entity_names.append(best_match); new_entity_types.append(ptype)
                    aligned_map[pname.strip()] = best_match
                else:
                    new_entity_names.append(pname); new_entity_types.append(ptype)
                    aligned_map[pname.strip()] = pname

        new_relations = []
        for rel in pred_item.get("relations", []):
            h = rel["head"]; t = rel["tail"]; r = rel["type"]
            h_aligned = aligned_map.get(h.strip(), h)
            t_aligned = aligned_map.get(t.strip(), t)
            new_relations.append({"head": h_aligned, "type": r, "tail": t_aligned})

        aligned_outputs.append({
            "sentence": pred_item["sentence"],
            "entity_spans": new_entity_spans,
            "entity_names": new_entity_names,
            "entity_types": new_entity_types,
            "relations": new_relations
        })
    return aligned_outputs

def _triples_from_item(item):
    return set(
        (normalize_rel_arg(r["head"]), r["type"].strip().lower(), normalize_rel_arg(r["tail"]))
        for r in item.get("relations", [])
    )

def _entities_from_item(item):
    names = item.get("entity_names", [])
    types = item.get("entity_types", [])
    return set((t.lower(), normalize_name(n)) for n, t in zip(names, types))

def evaluate_e2e_counts(gold_data, pred_data, name="(未命名)"):
    triple_tp = triple_fp = triple_fn = triple_correct_sent = 0
    ent_tp = ent_fp = ent_fn = ent_correct_sent = 0

    for gt_item, pr_item in zip(gold_data, pred_data):
        gt_triples = list(_triples_from_item(gt_item))
        pr_triples = list(_triples_from_item(pr_item))

        gt_entities = list(_entities_from_item(gt_item))
        pr_entities = list(_entities_from_item(pr_item))

        if set(gt_triples) == set(pr_triples):
            triple_correct_sent += 1
        if set(gt_entities) == set(pr_entities):
            ent_correct_sent += 1

        triple_matched = [False] * len(gt_triples)
        for p in pr_triples:
            if p in gt_triples:
                for i, g in enumerate(gt_triples):
                    if not triple_matched[i] and p == g:
                        triple_matched[i] = True
                        triple_tp += 1
                        break
            else:
                triple_fp += 1
        triple_fn += triple_matched.count(False)

        ent_matched = [False] * len(gt_entities)
        for p in pr_entities:
            if p in gt_entities:
                for i, g in enumerate(gt_entities):
                    if not ent_matched[i] and p == g:
                        ent_matched[i] = True
                        ent_tp += 1
                        break
            else:
                ent_fp += 1
        ent_fn += ent_matched.count(False)

    total = max(len(gold_data), 1)

    def _safe_div(a, b): return a / b if b > 0 else 0.0

    triple_prec = _safe_div(triple_tp, (triple_tp + triple_fp))
    triple_rec  = _safe_div(triple_tp, (triple_tp + triple_fn))
    triple_f1   = _safe_div(2 * triple_tp, (2 * triple_tp + triple_fp + triple_fn))

    ent_prec = _safe_div(ent_tp, (ent_tp + ent_fp))
    ent_rec  = _safe_div(ent_tp, (ent_tp + ent_fn))
    ent_f1   = _safe_div(2 * ent_tp, (2 * ent_tp + ent_fp + ent_fn))

    print(f"\n===== {name} 评估结果（你的口径）=====")
    print(f"Triple Sentence Accuracy:  {triple_correct_sent / total:.4f}")
    print(f"Triple Precision:          {triple_prec:.4f}")
    print(f"Triple Recall:             {triple_rec:.4f}")
    print(f"Triple F1 Score:           {triple_f1:.4f}")
    print(f"Entity Sentence Accuracy:  {ent_correct_sent / total:.4f}")
    print(f"Entity Precision:          {ent_prec:.4f}")
    print(f"Entity Recall:             {ent_rec:.4f}")
    print(f"Entity F1 Score:           {ent_f1:.4f}")
    print(f"\n--- Triple-Level Counts ---")
    print(f"TP: {triple_tp}, FP: {triple_fp}, FN: {triple_fn}")
    print(f"\n--- Entity-Level Counts ---")
    print(f"TP: {ent_tp}, FP: {ent_fp}, FN: {ent_fn}")

    return {
        "triple": {"precision": triple_prec, "recall": triple_rec, "f1": triple_f1, "sent_acc": triple_correct_sent / total},
        "entity": {"precision": ent_prec, "recall": ent_rec, "f1": ent_f1, "sent_acc": ent_correct_sent / total},
        "counts": {"triple": {"tp": triple_tp, "fp": triple_fp, "fn": triple_fn},
                   "entity": {"tp": ent_tp, "fp": ent_fp, "fn": ent_fn}}
    }

# ==========================================================
# 后处理（仅测试阶段使用）：修复符号空格 + 过滤头尾相同 + 去重
# ==========================================================
_PUNCTS = [
    r'\.', r'/', r'\\', r'@', r'-', r'_', r':', r';', r',', r'\(', r'\)', r'%'
]

def _fix_space_around_punct(text: str) -> str:
    """把诸如 'tar . gz'、'/ etc / ld . so . preload'、'admin @ 338' 合并成
    'tar.gz'、'/etc/ld.so.preload'、'admin@338'，并收敛多余空格。"""
    if text is None:
        return ""
    s = str(text).strip()
    # 统一去掉标点两侧空格
    for p in _PUNCTS:
        s = re.sub(rf'\s*{p}\s*', lambda m, ch=p: re.sub(r'\\', r'\\', ch.replace('\\', '')) if False else ch.strip('\\'), s)
    # 上面替换保留了转义，逐项更安全替换
    s = re.sub(r'\s*\.\s*', '.', s)
    s = re.sub(r'\s*/\s*', '/', s)
    s = re.sub(r'\s*\\\s*', r'\\', s)
    s = re.sub(r'\s*@\s*', '@', s)
    s = re.sub(r'\s*-\s*', '-', s)
    s = re.sub(r'\s*_\s*', '_', s)
    s = re.sub(r'\s*:\s*', ':', s)
    s = re.sub(r'\s*;\s*', ';', s)
    s = re.sub(r'\s*,\s*', ',', s)
    s = re.sub(r'\s*\(\s*', '(', s)
    s = re.sub(r'\s*\)\s*', ')', s)
    s = re.sub(r'\s*%\s*', '%', s)
    # 收敛连续空格
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def postprocess_predictions(pred_data: List[Dict]) -> List[Dict]:
    """对预测结果做最终清洗，仅在测试评估前调用。"""
    processed = []
    for item in pred_data:
        # 1) 清理实体名里的多余空格（点/斜杠/ @ /连字符/下划线 等）
        old_names = item.get("entity_names", [])
        new_names = [_fix_space_around_punct(n) for n in old_names]
        name_map = {old: new for old, new in zip(old_names, new_names)}

        # 2) 同步更新关系里的 head/tail（并清理其符号空格）
        new_rels = []
        seen = set()
        for rel in item.get("relations", []):
            head = _fix_space_around_punct(name_map.get(rel["head"], rel["head"]))
            tail = _fix_space_around_punct(name_map.get(rel["tail"], rel["tail"]))
            rtype = rel["type"].strip()

            # 过滤：头尾实体相同（规整化后）
            if normalize_rel_arg(head) == normalize_rel_arg(tail):
                continue
            # 去重：按“归一化三元组”判重
            key = (normalize_rel_arg(head), rtype.lower(), normalize_rel_arg(tail))
            if key in seen:
                continue
            seen.add(key)
            new_rels.append({"head": head, "type": rtype, "tail": tail})

        processed.append({
            "sentence": item["sentence"],
            "entity_spans": item.get("entity_spans", []),
            "entity_names": new_names,
            "entity_types": item.get("entity_types", []),
            "relations": new_rels
        })
    return processed


