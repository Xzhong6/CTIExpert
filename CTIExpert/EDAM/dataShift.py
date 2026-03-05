input_file = "output_results/different_triples.jsonl"
output_correct_file = "E:/PythonProject/NER/21-single验证Bert/output_correct.jsonl"
output_error_file = "E:/PythonProject/NER/21-single验证Bert/output_error.jsonl"

import json
import re

# 标准实体类型（首字母大写）
standard_types = {
    "Attacker", "Technique", "Tool", "Vulnerability", "File", "Industry",
    "Region", "MalwareFamily", "Organization"
}

# 创建类型映射，将大写版本映射到标准版本
type_mapping = {
    "ATTACKER": "Attacker",
    "TECHNIQUE": "Technique",
    "TOOL": "Tool",
    "VULNERABILITY": "Vulnerability",
    "FILE": "File",
    "INDUSTRY": "Industry",
    "REGION": "Region",
    "MALWAREFAMILY": "MalwareFamily",
    "ORGANIZATION": "Organization"
}

BIO_prefix = {t: t.upper() for t in standard_types}

valid_rels = {
    "Related_to", "Use", "Target_at", "Exploit", "Develop", "Located_at", "Belongs_to"
}


def tokenize(sentence):
    # 按单词+标点分词
    return re.findall(r"\w+|[^\w\s]", sentence)


def normalize_token(tok):
    return tok.strip().lower()


def parse_entities(entity_str):
    entities = []
    pattern = r'\(([^,]+?),\s*([^\)]+?)\)'
    matches = re.findall(pattern, entity_str)
    for match in matches:
        entity_name = match[0].strip()
        entity_type = match[1].strip()
        entities.append((entity_name, entity_type))
    return entities


def parse_relations(rel_str):
    relations = []
    pattern = r'\(([^,]+?),\s*([^,]+?),\s*([^\)]+?)\)'
    matches = re.findall(pattern, rel_str)
    for match in matches:
        head = match[0].strip()
        rel_type = match[1].strip()
        tail = match[2].strip()
        relations.append((head, rel_type, tail))
    return relations


def find_entity_span(tokens, entity):
    """精确匹配实体"""
    # 将实体名分词
    entity_tokens = [normalize_token(t) for t in tokenize(entity)]
    n = len(entity_tokens)

    # 在句子tokens中查找匹配的连续序列
    for i in range(len(tokens) - n + 1):
        # 检查当前窗口是否匹配实体tokens
        window_tokens = [normalize_token(tokens[i + j]) for j in range(n)]
        if window_tokens == entity_tokens:
            return [i, i + n]
    return None


def normalize_entity_type(entity_type):
    """标准化实体类型，只处理大小写不一致的情况"""
    if entity_type in type_mapping:
        return type_mapping[entity_type]
    # 如果实体类型已经是标准形式，直接返回
    if entity_type in standard_types:
        return entity_type
    # 其他情况（未知类型）返回None，表示跳过
    return None


correct_results = []
error_results = []

with open(input_file, "r", encoding="utf-8") as fin:
    for line_num, line in enumerate(fin, 1):
        try:
            js = json.loads(line)
            sentence = js["instruction"].strip()
            tokens = tokenize(sentence)
            entity_labels = ["O"] * len(tokens)
            entity_spans, entity_names, entity_types = [], [], []
            entity_pos_covered = set()
            output = js.get("output", "")

            print(f"\n=== 处理第 {line_num} 行 ===")
            print(f"句子: {sentence}")
            print(f"Output: {output}")

            # 检查是否有错误
            has_errors = False
            error_messages = []

            # 实体处理 - 只提取实体，不检查实体错误
            entity_map = {}
            if "Entities:" in output:
                entities_match = re.search(r'Entities:(.+?)(Relations:|$)', output, re.DOTALL)
                if entities_match:
                    entity_str = entities_match.group(1)
                    print(f"实体字符串: {entity_str}")

                    entities = parse_entities(entity_str)
                    print(f"解析出的实体: {entities}")

                    for entity_name, ent_type in entities:
                        entity_name = entity_name.strip()
                        ent_type = ent_type.strip()

                        # 标准化实体类型
                        normalized_type = normalize_entity_type(ent_type)
                        print(f"处理实体: '{entity_name}' 类型: '{ent_type}' -> '{normalized_type}'")

                        span = find_entity_span(tokens, entity_name)
                        if span:
                            s, e = span
                            print(f"  - 找到span: {s}-{e}, tokens: {tokens[s:e]}")

                            # 检查是否有重叠
                            overlap = any(pos in entity_pos_covered for pos in range(s, e))
                            if not overlap:
                                entity_spans.append([s, e])
                                entity_names.append(entity_name)
                                entity_types.append(normalized_type)
                                entity_map[entity_name] = (normalized_type, [s, e])

                                # 标注BIO标签
                                entity_labels[s] = "B-" + BIO_prefix[normalized_type]
                                for idx in range(s + 1, e):
                                    entity_labels[idx] = "I-" + BIO_prefix[normalized_type]
                                entity_pos_covered.update(range(s, e))
                                print(f"  - 成功标注实体")

            print(f"实体映射: {entity_map}")

            # 关系处理 - 只关注关系错误
            relations = []
            if "No relevant relations" not in output and "No relevant entities or relations identified" not in output:
                if "Relations:" in output:
                    rel_match = re.search(r'Relations:(.+)', output, re.DOTALL)
                    if rel_match:
                        rel_str = rel_match.group(1)
                        print(f"关系字符串: {rel_str}")

                        rels = parse_relations(rel_str)
                        print(f"解析出的关系: {rels}")

                        for head, rtype, tail in rels:
                            rtype = rtype.strip()
                            print(f"处理关系: '{head}' -[{rtype}]-> '{tail}'")

                            if rtype not in valid_rels:
                                error_msg = f"无效关系类型: '{rtype}'"
                                print(f"  - {error_msg}")
                                has_errors = True
                                # 为每个错误创建一个单独的错误记录
                                error_results.append({
                                    "Sentence": sentence,
                                    "Output": f"({head}, {rtype}, {tail})",
                                    "Reason": error_msg
                                })
                                continue

                            head_info = entity_map.get(head)
                            tail_info = entity_map.get(tail)

                            if head_info and tail_info:
                                head_type, head_span = head_info
                                tail_type, tail_span = tail_info
                                relations.append({
                                    "head": head,
                                    "type": rtype,
                                    "tail": tail,
                                    "head_span": head_span,
                                    "tail_span": tail_span
                                })
                                print(f"  - 成功添加关系")
                            else:
                                error_msg = f"关系中的实体未找到: head={head} ({head_info is not None}), tail={tail} ({tail_info is not None})"
                                print(f"  - {error_msg}")
                                has_errors = True
                                # 为每个错误创建一个单独的错误记录
                                error_results.append({
                                    "Sentence": sentence,
                                    "Output": f"({head}, {rtype}, {tail})",
                                    "Reason": error_msg
                                })

            # 构建输出对象
            out = {
                "sentence": sentence,
                "tokens": tokens,
                "entity_labels": entity_labels,
                "entity_spans": entity_spans,
                "entity_names": entity_names,
                "entity_types": entity_types,
                "relations": relations
            }

            # 如果没有关系错误，则放入正确文件
            if not has_errors:
                correct_results.append(out)
                print(f"该样本处理成功，将放入正确文件。找到 {len(entity_spans)} 个实体, {len(relations)} 个关系")

        except Exception as e:
            print(f"处理第 {line_num} 行时出错: {e}")
            # 为每个错误创建一个单独的错误记录
            error_results.append({
                "Sentence": js.get("instruction", "解析失败") if 'js' in locals() else "解析失败",
                "Output": js.get("output", "") if 'js' in locals() else "",
                "Reason": f"处理异常: {str(e)}"
            })
            continue

# 写入正确输出文件
with open(output_correct_file, "w", encoding="utf-8") as fout:
    for r in correct_results:
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")

# 写入错误输出文件 - 每个错误单独一行
with open(output_error_file, "w", encoding="utf-8") as fout:
    for r in error_results:
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\n=== 处理完成 ===")
print(f"正确样本数量: {len(correct_results)}")
print(f"错误记录数量: {len(error_results)}")
print(f"正确样本已保存到: {output_correct_file}")
print(f"错误记录已保存到: {output_error_file}")