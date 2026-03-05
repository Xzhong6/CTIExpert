import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, pipeline
from peft import PeftModel
from torch.nn.functional import cosine_similarity

# =========================
# 路径配置（可改为相对路径）
# ========================
base_model_path = "/home/z1152874733/workdir/models/Mistral-7B-Instruct-v0.3"
lora_model_path = "/home/z1152874733/workdir/saves/Mistral7B-Instruct-lora-sft"

base_model_path = "/home/z1152874733/workdir/models/Llama-3-8B-Instruct"
lora_model_path = "/home/z1152874733/workdir/saves/LLaMA3-8B/lora/APTtrainbert"

input_file_path = "APTtest-Final-440.txt"     # 测试集：每行一个 JSON 对象
input_file_path = "google.txt"     # 测试集：每行一个 JSON 对象
agent_examples_path = "agentexample.txt"      # 示例集：每行一个 JSON 数组
retrieved_output_path = "APTtest-lora-ready.json"       # 保存拼好的 few-shot prompts
final_output_path = "APT-lora-llama-output.json"        # 保存模型原始预测
pred_lines_path = "APT-lora-llama-output-lines.txt"     # 仅保存 output 字段（每行一条）
output_aligned_file = "ATTACKG-extracted-aligned.txt"   # 向量对齐后的文本

# 选择每个目标句子使用的示例数量
TOP_K = 7

# =========================
# Step 1: 加载测试数据
# =========================
print("[Step 1] Loading test data...")
with open(input_file_path, "r", encoding="utf-8") as f:
    raw_lines = [line.strip() for line in f if line.strip()]
test_data = [json.loads(line) for line in raw_lines if line.startswith('{"instruction":"')]
test_sentences = [entry["instruction"] for entry in test_data]
total_samples = len(test_sentences)
print(f"Loaded test samples: {total_samples}")

# =========================
# Step 2: 加载 agent 示例（逐行 JSON 数组；与测试集一一对应）
# =========================
print("[Step 2] Loading agent examples (per-line JSON arrays)...")
examples_per_line = []
with open(agent_examples_path, "r", encoding="utf-8") as f:
    for ln, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            examples_per_line.append([])
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, list):
                examples_per_line.append(obj)
            else:
                examples_per_line.append([])
        except Exception as e:
            print(f"  Warning: line {ln} in agentexample.txt is not valid JSON array, skip. Err={e}")
            examples_per_line.append([])

# 对齐长度（若 agentexample 行数少于测试行数，则缺的用空数组补齐）
if len(examples_per_line) < total_samples:
    examples_per_line += [[] for _ in range(total_samples - len(examples_per_line))]
print(f"Loaded agent example lines: {len(examples_per_line)}")

# =========================
# Step 3: 系统提示词
# =========================
print("[Step 3] Prepare system prompt...")
SYSTEM_PROMPT = """Analyze the following sentence and extract entities and relationships in the specified format.
You are an intelligent assistant specializing in APT (Advanced Persistent Threat) threat intelligence analysis.
Based on the following threat intelligence sentence, identify and extract entities and relationships using only the specified types. Output all triples, even if uncertain.
All outputs must be in English and follow the strict format below.
If entities and relationships are found, output in this format:
Entities:(name, entity type), (name, entity type)...
Relations:(entity1, relation, entity2), (entity1, relation, entity2)...
If only entities are found:
Entities:(name, entity type), (name, entity type)...
Relations:No relevant relations
If nothing found:
No relevant entities or relations identified
"""

# =========================
# Step 4: 构建 few-shot 提示词
# 规则：第 i 个目标句 → 取 agentexample 第 i 行的 JSON 数组，选前 K 个示例；不足则全部
# =========================
print("[Step 4] Building prompts from agent examples (per-line first-K, no filtering)...")

def _get_text(d, keys, default=""):
    """安全取字段；你的数据包含 instruction / input / output，这里仍做兼容"""
    if not isinstance(d, dict):
        return default
    for k in keys:
        v = d.get(k, None)
        if isinstance(v, str) and v.strip():
            return v
    return default

print("[Step 4] Building prompts from agent examples (per-line skip-first, take next-K)...")

final_prompt_data = []
for i, test_sentence in enumerate(test_sentences):
    ex_list = examples_per_line[i] if i < len(examples_per_line) else []
    # 跳过第一个，只取后面 K 个
    selected = ex_list[1:TOP_K+1] if isinstance(ex_list, list) else []

    retrieved_examples = []
    for j, ex in enumerate(selected, start=1):
        ex_instr = _get_text(ex, ["instruction", "input", "text", "sentence"])
        ex_out   = _get_text(ex, ["output", "label", "answer", "prediction"])
        if not ex_instr or not ex_out:
            continue
        ex_out_1line = ex_out.replace("\n", " ").replace("  ", " ").strip()
        retrieved_examples.append(f"Example {j}:\nInput: {ex_instr}\nOutput: {ex_out_1line}")

    example_block = "\n".join(retrieved_examples)
    if example_block:
        final_prompt = f"{SYSTEM_PROMPT}\n{example_block}\n\nInput:\n{test_sentence}"
    else:
        final_prompt = f"{SYSTEM_PROMPT}\n\nInput:\n{test_sentence}"

    final_prompt_data.append({
        "instruction": test_sentence,
        "prompt": final_prompt
    })

with open(retrieved_output_path, "w", encoding="utf-8") as f:
    json.dump(final_prompt_data, f, indent=2, ensure_ascii=False)
print(f"[Step 5] Prompts saved to: {retrieved_output_path}")

# =========================
# Step 6: 加载 LLM（合并 LoRA）
# =========================
print("[Step 6] Loading LLM model...")
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
).to("cuda")
model = PeftModel.from_pretrained(base_model, lora_model_path)
model = model.merge_and_unload().to("cuda").eval()

# 统一 pad_token_id，避免 warning
if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# =========================
# Step 7: 模型推理（启用采样）
# =========================
print("[Step 7] Generating predictions using LLM...")

def extract_structured_output(text):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    eos_tokens = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None

    outputs = pipe(
        prompt,
        max_new_tokens=512,
        eos_token_id=eos_tokens,
        do_sample=False,           # 启用采样
        temperature=0.7,          # 适中的温度值 - 平衡创造性和一致性
        top_p=0.75,               # nucleus sampling - 保留概率质量前85%的token
        return_full_text=True
    )
    return outputs[0]["generated_text"][len(prompt):].strip()

results = []
for idx, item in enumerate(final_prompt_data):
    print(f"\n--- Processing sentence {idx + 1}/{len(final_prompt_data)} ---")
    print("Input:", item["instruction"])
    print(f'Prompt:\n{item["prompt"]}\n')
    output = extract_structured_output(item["prompt"])
    print("Output:", output)
    results.append({
        "instruction": item["instruction"],
        "prompt": item["prompt"],
        "output": output
    })

with open(final_output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"[Step 8] Prediction complete. Output saved to: {final_output_path}")

# =========================
# Step 9: 评估（严格字符串匹配）
# =========================
print("[Step 9] Evaluating predictions...")

def extract_triples_eval(text):
    if "No relevant entities or relations identified" in text or "Relations:No relevant relations" in text:
        return []
    if "Relations:" not in text:
        return []
    rel_part = text.split("Relations:", 1)[-1].strip()
    return re.findall(r"\(\s*(.+?)\s*,\s*(.+?)\s*,\s*(.+?)\s*\)", rel_part)

def extract_entities_eval(text):
    if "Entities:" not in text:
        return []
    ent_part = text.split("Entities:", 1)[-1].split("Relations:")[0].strip()
    return re.findall(r"\(\s*(.+?)\s*,\s*(.+?)\s*\)", ent_part)

def clean_tuple(t):
    return tuple(x.strip().lower() for x in t)

with open(input_file_path, "r", encoding="utf-8") as f:
    gt_data = [json.loads(line.strip()) for line in f if line.strip().startswith('{"instruction":')]
with open(final_output_path, "r", encoding="utf-8") as f:
    pred_data = json.load(f)

triple_tp = triple_fp = triple_fn = triple_correct_sent = 0
ent_tp = ent_fp = ent_fn = ent_correct_sent = 0
total = len(pred_data)

for i in range(total):
    gt_triples = [clean_tuple(t) for t in extract_triples_eval(gt_data[i]["output"])]
    pred_triples = [clean_tuple(t) for t in extract_triples_eval(pred_data[i]["output"])]
    gt_entities = [clean_tuple(t) for t in extract_entities_eval(gt_data[i]["output"])]
    pred_entities = [clean_tuple(t) for t in extract_entities_eval(pred_data[i]["output"])]

    if set(gt_triples) == set(pred_triples):
        triple_correct_sent += 1
    if set(gt_entities) == set(pred_entities):
        ent_correct_sent += 1

    matched = [False] * len(gt_triples)
    for p in pred_triples:
        if p in gt_triples:
            for ii, g in enumerate(gt_triples):
                if not matched[ii] and p == g:
                    matched[ii] = True
                    triple_tp += 1
                    break
        else:
            triple_fp += 1
    triple_fn += matched.count(False)

    matched = [False] * len(gt_entities)
    for p in pred_entities:
        if p in gt_entities:
            for ii, g in enumerate(gt_entities):
                if not matched[ii] and p == g:
                    matched[ii] = True
                    ent_tp += 1
                    break
        else:
            ent_fp += 1
    ent_fn += matched.count(False)

print("\n=== Evaluation Results ===")
print(f"Sentence-Level Accuracy (Triples): {triple_correct_sent / total:.4f}")
print(f"Triple Precision: {triple_tp / (triple_tp + triple_fp):.4f}" if (triple_tp + triple_fp) else "0.0000")
print(f"Triple Recall: {triple_tp / (triple_tp + triple_fn):.4f}" if (triple_tp + triple_fn) else "0.0000")
triple_f1 = 2 * triple_tp / (2 * triple_tp + triple_fp + triple_fn) if (triple_tp + triple_fp + triple_fn) else 0.0
print(f"Triple F1: {triple_f1:.4f}")

print("\n--- Entity-Level ---")
print(f"Sentence-Level Accuracy (Entities): {ent_correct_sent / total:.4f}")
print(f"Entity Precision: {ent_tp / (ent_tp + ent_fp):.4f}" if (ent_tp + ent_fp) else "0.0000")
print(f"Entity Recall: {ent_tp / (ent_tp + ent_fn):.4f}" if (ent_tp + ent_fn) else "0.0000")
ent_f1 = 2 * ent_tp / (2 * ent_tp + ent_fp + ent_fn) if (ent_tp + ent_fp + ent_fn) else 0.0
print(f"Entity F1: {ent_f1:.4f}")

# =========================
# Step 10: 保存 prediction 中的 output 字段（每行一条）
# =========================
print("[Step 10] Saving plain output lines...")
with open(pred_lines_path, "w", encoding="utf-8") as f:
    for item in results:
        compressed = item["output"].replace("\n", " ").replace("  ", " ").strip()
        f.write(compressed + "\n")
print(f"Saved to {pred_lines_path}")

# =========================
# Step 11: 实体向量对齐 + 再评估
# =========================
print("[Step 11] Vector-based entity alignment and re-evaluation...")

# 向量模型（可替换为 ECBERT/CTI-BERT/ATTACK-BERT 等）
model_name = "/home/z1152874733/workdir/merge/models/SecureBERT"
tokenizer_vec = AutoTokenizer.from_pretrained(model_name)
model_vec = AutoModel.from_pretrained(model_name).eval().to("cuda")

def get_embedding(text):
    inputs = tokenizer_vec(text, return_tensors="pt", truncation=True, padding=True).to("cuda")
    with torch.no_grad():
        outputs = model_vec(**inputs)
    last_hidden = outputs.last_hidden_state
    mask = inputs['attention_mask'].unsqueeze(-1)
    mean_emb = (last_hidden * mask).sum(1) / mask.sum(1)
    return mean_emb.squeeze()

def extract_entities(text):
    if "Entities:" not in text:
        return []
    ent_part = text.split("Entities:", 1)[-1].split("Relations:")[0].strip()
    return re.findall(r"\(([^,]+?),\s*([^)]+?)\)", ent_part)

def extract_triples(text):
    if "No relevant entities or relations identified" in text:
        return []
    if "Relations:No relevant relations" in text:
        return []
    if "Relations:" not in text:
        return []
    rel_part = text.split("Relations:", 1)[-1].strip()
    return re.findall(r"\(([^,]+?),\s*([^,]+?),\s*([^)]+?)\)", rel_part)

def clean_tuple2(t):
    return tuple(x.strip().lower() for x in t)

with open(input_file_path, "r", encoding="utf-8") as f_gt, open(pred_lines_path, "r", encoding="utf-8") as f_pred:
    gt_data2 = [json.loads(line) for line in f_gt if line.strip()]
    pred_lines = [line.strip() for line in f_pred if line.strip()]

# === 向量相似度实体对齐（逐实体在同句同类型里取最高分 + 阈值判断） ===
SIM_THRESHOLD = 0.95  # 你可按需调整
aligned_outputs = []

def get_vec_cached(cache: dict, text: str):
    # 以原文作为嵌入输入（不做 lower），避免丢失域名/大小写等信息
    if text not in cache:
        cache[text] = get_embedding(text)
    return cache[text]

for gt_line, pred_line in zip(gt_data2, pred_lines):
    gt_ents = extract_entities(gt_line["output"])   # [(name, type), ...]
    pred_ents = extract_entities(pred_line)         # [(name, type), ...]

    # 1) 预建一个查找表：精确匹配时用（不改变原有精确命中逻辑）
    gt_ent_exact = {(name.strip().lower(), etype): name for name, etype in gt_ents}

    # 2) 为本句话缓存向量，避免重复算
    gt_vec_cache = {}
    pred_vec_cache = {}

    aligned_map = {}   # 预测名（原文）→ 对齐后的 GT 名（或自身）
    aligned_ents = []

    for pname, ptype in pred_ents:
        pkey = (pname.strip().lower(), ptype)

        # 2.1 先尝试精确命中（不走相似度）
        if pkey in gt_ent_exact:
            chosen = gt_ent_exact[pkey]
            aligned_ents.append((chosen, ptype))
            aligned_map[pname.strip()] = chosen
            continue

        # 2.2 在同类型 GT 中做"最高相似度"选择
        #     若没有同类型 GT，直接保留原样
        same_type_gt = [(gname, gtype) for gname, gtype in gt_ents if gtype == ptype]
        if not same_type_gt:
            aligned_ents.append((pname, ptype))
            aligned_map[pname.strip()] = pname
            continue

        pvec = get_vec_cached(pred_vec_cache, pname.strip())

        best_sim = -1.0
        best_name = None
        for gname, _ in same_type_gt:
            gvec = get_vec_cached(gt_vec_cache, gname.strip())
            sim = cosine_similarity(pvec, gvec, dim=0).item()
            if sim > best_sim:
                best_sim = sim
                best_name = gname

        # 2.3 只有当"最高分 ≥ 阈值"时对齐，否则保持原样
        if best_name is not None and best_sim >= SIM_THRESHOLD:
            aligned_ents.append((best_name, ptype))
            aligned_map[pname.strip()] = best_name
        else:
            aligned_ents.append((pname, ptype))
            aligned_map[pname.strip()] = pname

    # 3) 用映射同步替换关系里的实体名
    raw_relations = extract_triples(pred_line)
    aligned_relations = []
    for h, r, t in raw_relations:
        h_aligned = aligned_map.get(h.strip(), h)
        t_aligned = aligned_map.get(t.strip(), t)
        aligned_relations.append((h_aligned, r, t_aligned))

    # 4) 组装输出
    ents_str = ", ".join(f"({a}, {b})" for a, b in aligned_ents)
    if aligned_relations:
        rels_str = ", ".join(f"({h}, {r}, {t})" for h, r, t in aligned_relations)
        final_line = f"Entities:{ents_str} Relations:{rels_str}"
    else:
        final_line = f"Entities:{ents_str} Relations:No relevant relations"

    aligned_outputs.append(final_line)

# === 写入对齐结果 ===
with open(output_aligned_file, "w", encoding="utf-8") as fout:
    for line in aligned_outputs:
        fout.write(line.strip() + "\n")

print(f"Aligned outputs saved to: {output_aligned_file}")

# === 对齐前后评估函数 ===
def evaluate(gt_data, pred_lines, name="(未命名)"):
    triple_tp = triple_fp = triple_fn = triple_correct_sent = 0
    ent_tp = ent_fp = ent_fn = ent_correct_sent = 0

    for gt_line, pred_line in zip(gt_data, pred_lines):
        gt_triples = [clean_tuple(t) for t in extract_triples(gt_line["output"])]
        pred_triples = [clean_tuple(t) for t in extract_triples(pred_line)]

        gt_entities = [clean_tuple(t) for t in extract_entities(gt_line["output"])]
        pred_entities = [clean_tuple(t) for t in extract_entities(pred_line)]

        if set(gt_triples) == set(pred_triples):
            triple_correct_sent += 1
        if set(gt_entities) == set(pred_entities):
            ent_correct_sent += 1

        triple_matched = [False] * len(gt_triples)
        for p in pred_triples:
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
        for p in pred_entities:
            if p in gt_entities:
                for i, g in enumerate(gt_entities):
                    if not ent_matched[i] and p == g:
                        ent_matched[i] = True
                        ent_tp += 1
                        break
            else:
                ent_fp += 1
        ent_fn += ent_matched.count(False)

    total = len(gt_data)
    print(f"\n===== {name} 评估结果 =====")
    print(f"Triple Sentence Accuracy:  {triple_correct_sent / total:.4f}")
    print(f"Triple Precision:          {triple_tp / (triple_tp + triple_fp):.4f}" if (triple_tp + triple_fp) else "0.0000")
    print(f"Triple Recall:             {triple_tp / (triple_tp + triple_fn):.4f}" if (triple_tp + triple_fn) else "0.0000")
    triple_f1 = 2 * triple_tp / (2 * triple_tp + triple_fp + triple_fn) if (triple_tp + triple_fp + triple_fn) else 0.0
    print(f"Triple F1 Score:           {triple_f1:.4f}")
    print(f"Entity Sentence Accuracy:  {ent_correct_sent / total:.4f}")
    print(f"Entity Precision:          {ent_tp / (ent_tp + ent_fp):.4f}" if (ent_tp + ent_fp) else "0.0000")
    print(f"Entity Recall:             {ent_tp / (ent_tp + ent_fn):.4f}" if (ent_tp + ent_fn) else "0.0000")
    ent_f1 = 2 * ent_tp / (2 * ent_tp + ent_fp + ent_fn) if (ent_tp + ent_fp + ent_fn) else 0.0
    print(f"Entity F1 Score:           {ent_f1:.4f}")
    print(f"\n--- Triple-Level Counts ---")
    print(f"TP: {triple_tp}, FP: {triple_fp}, FN: {triple_fn}")
    print(f"\n--- Entity-Level Counts ---")
    print(f"TP: {ent_tp}, FP: {ent_fp}, FN: {ent_fn}")

# === 评估对齐前和对齐后效果 ===
evaluate(gt_data2, pred_lines, name="原始预测")
evaluate(gt_data2, aligned_outputs, name="向量对齐后")