"""

Bert输出
Sentence:In 2019, the APT33 group was temporarily linked to the Shamoon operations in the Middle East in 2018.Entities:(APT33,ATTACKER)(Shamoon,MALWAREFAMILY)(Middle East,REGION)Relations:  (APT33, Use, Shamoon)  (APT33, Target_at, Middle East)
Sentence:Tonto Team abuses a legitimate and signed Microsoft executable to launch a malicious DLL.Entities:(Tonto Team,ATTACKER)Relations:No relevant relations
Sentence:During Frankenstein, the threat actors ran a command script to set up persistence as a scheduled task named "WinUpdate", as well as other encoded commands from the command-lineNo relevant entities or relations identifiedRelations:No relevant relations

Sentence:In 2019, the APT33 group was temporarily linked to the Shamoon operations in the Middle East in 2018.Entities:(APT33,ATTACKER)(Shamoon,MALWAREFAMILY)(Middle East,REGION)Relations:  (APT33, Use, Shamoon)  (APT33, Target_at, Middle East)
Sentence:Tonto Team abuses a legitimate and signed Microsoft executable to launch a malicious DLL.Entities:(Tonto Team,ATTACKER)Relations:No relevant relations
Sentence:During Frankenstein, the threat actors ran a command script to set up persistence as a scheduled task named "WinUpdate", as well as other encoded commands from the command-line No relevant entities or relations identified


LLM-agent输出
Entities:(MuddyWater, Attacker), (MOIS, Organization), (Middle East, Region) Relations:(MuddyWater, Affiliated_with, MOIS), (MuddyWater, Located_at, Middle East)
Entities: Relations:No relevant relations
Entities:(Stealth Falcon, MalwareFamily) Relations:No relevant relations


标准JSON
"output":"Entities:(Kimsuky, Attacker), (MalwareFamily, MalwareFamily) Relations:No relevant relations"}
"output":"Entities:(APT33, Attacker), (Shamoon, MalwareFamily), (Middle East, Region)\nRelations:(APT33, Related_to, Shamoon), (APT33, Target_at, Middle East)"}
"output":"No relevant entities or relations identified"}


"""
import re
import json
import os


def extract_triples_from_line(line):
    """从一行文本中提取实体和关系三元组"""
    entities = []
    relations = []

    # 检查是否有"No relevant"标记
    if "No relevant relations" in line or "No relevant entities or relations identified" in line:
        return entities, relations

    # 提取实体
    entity_pattern = r'\(([^,]+?)\s*,\s*([^,]+?)\)'
    entity_matches = re.findall(entity_pattern, line)
    for match in entity_matches:
        entity = (match[0].strip(), match[1].strip())
        entities.append(entity)

    # 提取关系
    relation_pattern = r'\(([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\)'
    relation_matches = re.findall(relation_pattern, line)
    for match in relation_matches:
        relation = (match[0].strip(), match[1].strip(), match[2].strip())
        relations.append(relation)

    return entities, relations


def extract_sentence(line):
    """从文件A的行中提取句子"""
    if line.startswith("Sentence:"):
        entities_start = line.find("Entities:")
        if entities_start != -1:
            sentence = line[len("Sentence:"):entities_start].strip()
            return sentence
    return ""


def process_files_common_triples(fileA_path, fileB_path, output_dir):
    """处理两个文件并提取共同的三元组"""
    common_results = []
    different_results = []

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    with open(fileA_path, 'r', encoding='utf-8') as fA, open(fileB_path, 'r', encoding='utf-8') as fB:
        for i, (lineA, lineB) in enumerate(zip(fA, fB)):
            print(f"\n=== 处理第 {i + 1} 对行 ===")

            # 从文件A提取句子
            sentence = extract_sentence(lineA)
            if not sentence:
                print("未找到句子，跳过")
                continue

            # 提取三元组
            entitiesA, relationsA = extract_triples_from_line(lineA)
            entitiesB, relationsB = extract_triples_from_line(lineB)

            print(f"句子: {sentence}")
            print(f"文件A关系: {relationsA}")
            print(f"文件B关系: {relationsB}")

            # 找出共同的三元组
            common_relations = []
            for rel in relationsA:
                if rel in relationsB:
                    common_relations.append(rel)
                    print(f"发现共同关系: {rel}")

            # 找出不同的三元组
            different_relations = []
            # 文件A独有的关系
            for rel in relationsA:
                if rel not in relationsB:
                    different_relations.append(('A', rel))
                    print(f"发现文件A独有的关系: {rel}")
            # 文件B独有的关系
            for rel in relationsB:
                if rel not in relationsA:
                    different_relations.append(('B', rel))
                    print(f"发现文件B独有的关系: {rel}")

            # 处理共同的三元组
            if common_relations:
                # 为每个共同的三元组创建输出
                for triple in common_relations:
                    # 查找实体类型（优先使用文件A的实体信息）
                    entity1_type = "Unknown"
                    entity2_type = "Unknown"

                    for entity, etype in entitiesA:
                        if entity == triple[0]:
                            entity1_type = etype
                        if entity == triple[2]:
                            entity2_type = etype

                    # 如果在文件A中没找到，尝试文件B
                    if entity1_type == "Unknown" or entity2_type == "Unknown":
                        for entity, etype in entitiesB:
                            if entity == triple[0] and entity1_type == "Unknown":
                                entity1_type = etype
                            if entity == triple[2] and entity2_type == "Unknown":
                                entity2_type = etype

                    # 构建output字符串
                    entities_str = f"({triple[0]}, {entity1_type}) ,({triple[2]}, {entity2_type})"
                    relations_str = f"({triple[0]}, {triple[1]}, {triple[2]})"

                    output_str = f"Entities: {entities_str}Relations: {relations_str}"

                    # 创建JSON对象
                    result = {
                        "instruction": sentence,
                        "input": None,
                        "output": output_str
                    }
                    common_results.append(result)
                    print(f"生成共同三元组JSON行: {json.dumps(result, ensure_ascii=False)}")

            # 处理不同的三元组
            for source, triple in different_relations:
                # 确定使用哪个文件的实体信息
                entities_source = entitiesA if source == 'A' else entitiesB

                # 查找实体类型
                entity1_type = "Unknown"
                entity2_type = "Unknown"

                for entity, etype in entities_source:
                    if entity == triple[0]:
                        entity1_type = etype
                    if entity == triple[2]:
                        entity2_type = etype

                # 构建output字符串
                entities_str = f"({triple[0]}, {entity1_type}) ,({triple[2]}, {entity2_type})"
                relations_str = f"({triple[0]}, {triple[1]}, {triple[2]})"

                output_str = f"Entities: {entities_str}Relations: {relations_str}"

                # 创建JSON对象
                result = {
                    "instruction": sentence,
                    "input": None,
                    "output": output_str
                }
                different_results.append(result)
                print(f"生成不同三元组JSON行: {json.dumps(result, ensure_ascii=False)}")

    # 写入共同三元组文件
    common_output_path = os.path.join(output_dir, "common_triples.jsonl")
    with open(common_output_path, 'w', encoding='utf-8') as f:
        for result in common_results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    # 写入不同三元组文件
    different_output_path = os.path.join(output_dir, "different_triples.jsonl")
    with open(different_output_path, 'w', encoding='utf-8') as f:
        for result in different_results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    # 写入统计信息
    stats = {
        "total_sentences": i + 1,
        "common_triples_count": len(common_results),
        "different_triples_count": len(different_results),
        "fileA_path": fileA_path,
        "fileB_path": fileB_path
    }

    stats_path = os.path.join(output_dir, "processing_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n=== 处理完成 ===")
    print(f"共处理 {i + 1} 个句子")
    print(f"找到 {len(common_results)} 个共同三元组")
    print(f"找到 {len(different_results)} 个不同三元组")
    print(f"共同三元组保存到: {common_output_path}")
    print(f"不同三元组保存到: {different_output_path}")
    print(f"统计信息保存到: {stats_path}")


# 使用示例
if __name__ == "__main__":
    fileA_path = "Bert.txt"  # 替换为你的文件A路径
    fileB_path = "LLMAgent.txt"  # 替换为你的文件B路径
    output_dir = "output_results"  # 输出目录

    # 处理文件
    process_files_common_triples(fileA_path, fileB_path, output_dir)


