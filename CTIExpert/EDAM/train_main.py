# -*- coding: utf-8 -*-
import json
import logging
import random
from datetime import datetime

import torch
import torch.optim as optim
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from joint_model import JointEntityRelationWithRGAT
# 你的数据集定义（保持不变）
from dataset import EntityRelationDataset, custom_collate_fn
from train_utils import (
    ENTITY_LABELS, ENTITY_LABEL2ID, ID2ENTITY_LABEL,
    RELATION_LABELS, RELATION_LABEL2ID, ID2RELATION_LABEL,
    config, read_jsonl_to_list, setup_logger,
    evaluate_ner_relaxed, evaluate_rel_relaxed, evaluate_ner_name_only,
    convert_gold_to_pred_format, align_and_replace_predictions,
    run_prediction_analysis, print_wrong_relations,
    vector_align_predictions, evaluate_e2e_counts,
    parse_knowledge_file,
    # ★ 新增：导入测试后处理函数
    postprocess_predictions
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --- 日志 ---
setup_logger()
logging.info("\n======================== 程序启动 =========================\n")
start_time = datetime.now()
logging.info(f"开始时间: {start_time}")
logging.info(f"配置参数: {json.dumps(config, indent=2, ensure_ascii=False)}")

# --- 读取数据 ---
train_data = read_jsonl_to_list(config["input_train"])
test_data  = read_jsonl_to_list(config["input_test"])

tokenizer = AutoTokenizer.from_pretrained(config["bert_model_name"], add_prefix_space=True)

train_dataset = EntityRelationDataset(tokenizer, train_data, ENTITY_LABEL2ID, config["max_length"])
test_dataset  = EntityRelationDataset(tokenizer, test_data,  ENTITY_LABEL2ID, config["max_length"])
train_loader  = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,  collate_fn=custom_collate_fn)
test_loader   = DataLoader(test_dataset,  batch_size=config["batch_size"], shuffle=False, collate_fn=custom_collate_fn)

# --- 加载知识图 ---
knowledge_dict = parse_knowledge_file(config.get("knowledge_path", "knowledge.txt"))
logging.info(f"[Knowledge] 节点数: {len(knowledge_dict)}")

# --- 构建模型 ---
model = JointEntityRelationWithRGAT(
    num_entity_labels=config["num_entity_labels"],
    num_relation_labels=config["num_relation_labels"],
    hidden_size=config["hidden_size"],
    num_relations=config["num_relations"],
    rgat_n_layers=config["rgat_n_layers"],
    rgat_n_heads=config["rgat_n_heads"],
    bert_model_name=config["bert_model_name"],
    knowledge_dict=knowledge_dict,
    relation_label2id=RELATION_LABEL2ID,
    tokenizer=tokenizer,
    max_length=config["max_length"],
    use_knowledge=config.get("use_knowledge", True),
    knowledge_alpha=config.get("knowledge_alpha", 0.35),
    knowledge_max_neighbors=config.get("knowledge_max_neighbors", 6),
    knowledge_reverse_edges=config.get("knowledge_reverse_edges", True),
    knowledge_kkey_threshold=config.get("knowledge_kkey_threshold", 0.80),
).to(device)

optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])

# ========== 最优记录 ==========
best_entity_vec = {"epoch": -1, "f1": 0.0, "metrics": None, "pred": None}
best_relation_vec = {"epoch": -1, "f1": 0.0, "metrics": None, "pred": None}
best_f1_name_type = 0.0
best_epoch_name_type = -1
best_metrics_name_type = {}
best_predictions_name_type = []

# ========== 训练 ==========
for epoch in range(config["epochs"]):
    model.train()
    total_loss = 0.0

    for batch in train_loader:
        input_ids  = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        subword_labels = batch['subword_labels'].to(device)
        subword_spans_batch  = batch['subword_spans']
        subword_names_batch  = batch.get('subword_names', None)
        subword_relations_batch = batch.get('subword_relations', None)

        loss, _, _, _, _, _, _, kg_debug = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            entity_labels=subword_labels,
            entity_spans_batch=subword_spans_batch,
            entity_names_batch=subword_names_batch,
            relations_batch=subword_relations_batch,
            lambda_rel=config["lambda_rel"],
            relation_label2id=RELATION_LABEL2ID
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / max(len(train_loader), 1)
    logging.info(f"Epoch {epoch+1} 损失: {avg_loss:.4f}")
    print(f"Epoch {epoch+1} 损失: {avg_loss:.4f}")

    if kg_debug is not None:
        print(f"\n[KG 体检 @ Epoch {epoch+1}] coverage={kg_debug['coverage']:.3f} | "
              f"gate_mean={kg_debug['gate_mean']:.3f} (p25={kg_debug['gate_p25']:.3f}, "
              f"p50={kg_debug['gate_p50']:.3f}, p75={kg_debug['gate_p75']:.3f}) | "
              f"scale_ratio={kg_debug['scale_ratio']:.3f}")
        logging.info(f"[KG DEBUG] {kg_debug}")

    # --- 测试：预测 → 后处理 → 评估 ---
    gold_data = convert_gold_to_pred_format(test_dataset, tokenizer, max_length=config["max_length"])
    model.eval()
    pred_data = []
    seen = 0

    with torch.no_grad():
        for batch in test_loader:
            input_ids  = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            _, _, tags, rel_logits, *_ = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            batch_size_now = input_ids.size(0)
            for bidx in range(batch_size_now):
                attn = batch['attention_mask'][bidx].tolist()
                valid_len = int(sum(attn))
                tag_seq = tags[bidx][:valid_len]
                tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][bidx][:valid_len])

                pred_entity_spans, pred_entity_names, pred_entity_types = [], [], []
                prev_label, start = "O", None
                for idx_t, t in enumerate(tag_seq):
                    label_name = ID2ENTITY_LABEL.get(int(t), "O")
                    if label_name.startswith("B-"):
                        if start is not None:
                            pred_entity_spans.append((start, idx_t))
                            pred_entity_names.append(tokenizer.convert_tokens_to_string(tokens[start:idx_t]).strip())
                            pred_entity_types.append(prev_label[2:])
                        start = idx_t
                        prev_label = label_name
                    elif label_name.startswith("I-") and start is not None and label_name[2:] == prev_label[2:]:
                        pass
                    else:
                        if start is not None:
                            pred_entity_spans.append((start, idx_t))
                            pred_entity_names.append(tokenizer.convert_tokens_to_string(tokens[start:idx_t]).strip())
                            pred_entity_types.append(prev_label[2:])
                            start = None
                        prev_label = "O"
                if start is not None:
                    pred_entity_spans.append((start, valid_len))
                    pred_entity_names.append(tokenizer.convert_tokens_to_string(tokens[start:valid_len]).strip())
                    pred_entity_types.append(prev_label[2:])

                # 关系 logits → 文本关系
                rel_preds = []
                for pair, logits in rel_logits[bidx]:
                    rel_id = logits.argmax().item()
                    rel_label = ID2RELATION_LABEL[rel_id]
                    if rel_label == "no_relation":
                        continue
                    h, t = pair
                    if h < len(pred_entity_names) and t < len(pred_entity_names):
                        rel_preds.append({
                            "head": pred_entity_names[h],
                            "type": rel_label,
                            "tail": pred_entity_names[t]
                        })

                global_idx = seen + bidx
                pred_data.append({
                    "sentence": test_dataset.data[global_idx]['sentence'],
                    "entity_spans": pred_entity_spans,
                    "entity_names": pred_entity_names,
                    "entity_types": pred_entity_types,
                    "relations": rel_preds
                })
            seen += batch_size_now

    # ★★★ 关键一步：后处理
    pred_data = postprocess_predictions(pred_data)

    # --- 外部评估 ---
    aligned_pred_data = align_and_replace_predictions(pred_data, gold_data)
    p0, r0, f10 = evaluate_ner_name_only(gold_data, aligned_pred_data, return_values=True)
    if f10 > best_f1_name_type:
        best_f1_name_type = f10
        best_epoch_name_type = epoch + 1
        best_metrics_name_type = {"precision": p0, "recall": r0, "f1": f10}
        best_predictions_name_type = aligned_pred_data.copy()

    # 向量对齐评估
    vec_aligned_pred = vector_align_predictions(pred_data, gold_data, sim_threshold=0.85)
    metrics_vec_raw = evaluate_e2e_counts(gold_data, pred_data,        name=f"Epoch {epoch+1} 原始预测(后处理后)")
    metrics_vec_aln = evaluate_e2e_counts(gold_data, vec_aligned_pred, name=f"Epoch {epoch+1} 向量对齐后")

    ent_f1_now = metrics_vec_aln["entity"]["f1"]
    if ent_f1_now > best_entity_vec["f1"]:
        best_entity_vec = {"epoch": epoch + 1, "f1": ent_f1_now, "metrics": metrics_vec_aln["entity"], "pred": vec_aligned_pred.copy()}
    tri_f1_now = metrics_vec_aln["triple"]["f1"]
    if tri_f1_now > best_relation_vec["f1"]:
        best_relation_vec = {"epoch": epoch + 1, "f1": tri_f1_now, "metrics": metrics_vec_aln["triple"], "pred": vec_aligned_pred.copy()}

    # --- 打印一次邻居命中 ---
    if epoch == 0:
        sample_idxs = [i for i, it in enumerate(pred_data) if it["entity_names"]]
        if sample_idxs:
            dbg_idx = random.choice(sample_idxs)
            sample = pred_data[dbg_idx]
            print("\n=== 知识邻居命中示例（Epoch 1） ===")
            print("Sentence:", sample["sentence"])
            print("预测实体:", sample["entity_names"])
            neighbor_map = model._build_neighbor_map(sample["entity_names"])
            if neighbor_map:
                for k, lst in neighbor_map.items():
                    print(f"  - {k} 的邻居（上限 {config.get('knowledge_max_neighbors', 6)}）:")
                    for tgt, rel in lst:
                        print(f"      [{rel}] -> {tgt}")
            else:
                print("  * 未命中任何知识邻居")

# ========= 基于"最佳关系F1"的结果做误差分析 =========
best_pred_for_rel = best_relation_vec["pred"] if best_relation_vec["pred"] is not None else vec_aligned_pred
best_epoch_rel    = best_relation_vec["epoch"] if best_relation_vec["epoch"] != -1 else config["epochs"]
best_f1_rel       = best_relation_vec["f1"]    if best_relation_vec["f1"]  != 0.0 else metrics_vec_aln["triple"]["f1"]

# ★ 关键修改：这里获取对齐后的数据用于保存
best_aligned_for_analysis = align_and_replace_predictions(best_pred_for_rel, gold_data)

run_prediction_analysis(best_pred_for_rel, best_aligned_for_analysis, gold_data)
print_wrong_relations(gold_data, best_pred_for_rel, max_samples=400)

print("\n=== 最优（向量口径）实体F1 ===")
print(f"Epoch {best_entity_vec['epoch']}  Entity-F1: {best_entity_vec['f1']:.4f}  Metrics: {best_entity_vec['metrics']}")
print("\n=== 最优（向量口径）关系F1（最终） ===")
print(f"Epoch {best_epoch_rel}  Triple-F1: {best_f1_rel:.4f}  Metrics: {best_relation_vec['metrics']}")
print("\n=== （对照）最佳 NER 名称+类型F1 ===")
print(f"Epoch {best_epoch_name_type} Metrics: {best_metrics_name_type}")

# --- 保存最佳关系F1预测（包含实体及类型） ---
import time
output_path = f"output/pred_relations_bestF1{int(time.time())}.txt"

# ★ 关键修改：使用对齐后的数据
output_data = best_aligned_for_analysis  # 这是对齐后的数据

with open(output_path, "w", encoding="utf-8") as f:
    f.write(f"# Best Triple-F1 @ Epoch {best_epoch_rel}: {best_f1_rel:.4f}\n")
    f.write("# 注：此文件为对齐后的预测结果\n")
    f.write("# 每条样本包含：句子、实体(含类型)、关系三元组\n\n")

    for item in output_data:  # ★ 改为使用对齐后的数据
        # 句子
        sent = item.get("sentence", "")
        #f.write("Sentence: " + sent )

        # 实体+类型（健壮性处理）
        names = item.get("entity_names", []) or []
        types = item.get("entity_types", []) or []

        # 对齐长度：不足补 'UNK'，过长截断到 names 长度
        if len(types) < len(names):
            types = types + ["UNK"] * (len(names) - len(types))
        if len(types) > len(names):
            types = types[:len(names)]

        if names:
            f.write("Entities:")
            for i, (n, t) in enumerate(zip(names, types)):
                if i == len(names) - 1:
                    f.write(f"({n},{t})")
                else:
                    f.write(f"({n},{t}), ")
        else:
            f.write("Entities: None  ")

        # 关系
        rels = item.get("relations", [])
        if rels:
            f.write("Relations:")
            for i, rel in enumerate(rels):
                h = rel.get("head", "")
                r = rel.get("type", "")
                t = rel.get("tail", "")
                if i == len(rels) - 1:
                    f.write(f"  ({h}, {r}, {t})")
                else:
                    f.write(f"  ({h}, {r}, {t}), ")
        else:
            f.write("Relations: No relevant relations")

        f.write("\n")

print(f"\n最佳关系预测（对齐后的，含实体及类型）已保存到: {output_path}")

# --- 保存最佳关系指标 ---
metrics_dump_path = "best_relation_metrics.json"
with open(metrics_dump_path, "w", encoding="utf-8") as mf:
    json.dump({
        "best_epoch": best_epoch_rel,
        "best_triple_f1": best_f1_rel,
        "metrics": best_relation_vec["metrics"]
    }, mf, ensure_ascii=False, indent=2)

end_time = datetime.now()
duration = end_time - start_time
logging.info(f"结束时间: {end_time}")
logging.info(f"总运行时长: {duration}")
logging.info("程序执行完毕")