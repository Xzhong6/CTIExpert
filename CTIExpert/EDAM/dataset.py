from torch.utils.data import Dataset
import torch

class EntityRelationDataset(Dataset):
    """
    自定义数据集类：
    将原始词级别标注数据转换为 BERT 子词级别张量
    不添加 [CLS] [SEP]，保证标签对齐
    """

    def __init__(self, tokenizer, data, label2id, max_length=128):
        """
        参数:
            tokenizer: 预训练 BERT 分词器
            data: 列表，每条包含 sentence, tokens, entity_labels, entity_spans, entity_names, relations
            label2id: BIO 标签到 ID 映射
            max_length: 最大序列长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        sentence = sample["sentence"]
        word_tokens = sample.get("tokens", sentence.split())  # 词级token
        word_labels = sample["entity_labels"]                # 词级标签

        # ===== Step1: 编码输入（禁用特殊符号） =====
        encoding = self.tokenizer(
            word_tokens,
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,   # ✅ 禁止CLS、SEP，避免偏移
            return_tensors='pt'
        )

        word_ids = encoding.word_ids(0)

        # ===== Step2: 词级BIO → 子词级BIO =====
        subword_labels = []
        prev_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                subword_labels.append(self.label2id["O"])
            else:
                label = word_labels[word_idx]
                # 同一单词拆成多个子词时，后续子词用 I-
                if word_idx == prev_word_idx and label.startswith("B-"):
                    label = "I-" + label[2:]
                subword_labels.append(self.label2id.get(label, self.label2id["O"]))
            prev_word_idx = word_idx

        # ===== Step3: 词级span → 子词span =====
        subword_spans = []
        subword_names = []
        for (w_start, w_end), name in zip(sample.get("entity_spans", []), sample.get("entity_names", [])):
            s_idx = e_idx = None
            for i, word_idx in enumerate(word_ids):
                if word_idx == w_start and s_idx is None:
                    s_idx = i
                if word_idx == w_end - 1:
                    e_idx = i + 1
            if s_idx is not None and e_idx is not None:
                subword_spans.append((s_idx, e_idx))
                eid = encoding['input_ids'][0][s_idx:e_idx]
                subword_names.append(self.tokenizer.decode(eid, skip_special_tokens=True).replace(" ", ""))

        # ===== Step4: 关系映射到子词索引 =====
        subword_relations = []
        for rel in sample.get("relations", []):
            try:
                hidx = sample["entity_names"].index(rel["head"])
                tidx = sample["entity_names"].index(rel["tail"])
                if hidx < len(subword_spans) and tidx < len(subword_spans):
                    subword_relations.append({
                        "head": subword_names[hidx],
                        "type": rel["type"],
                        "tail": subword_names[tidx],
                        "head_span": subword_spans[hidx],
                        "tail_span": subword_spans[tidx],
                    })
            except Exception:
                continue

        # ===== Step5: Padding标签 =====
        if len(subword_labels) < self.max_length:
            subword_labels += [self.label2id["O"]] * (self.max_length - len(subword_labels))
        else:
            subword_labels = subword_labels[:self.max_length]

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'subword_labels': torch.tensor(subword_labels, dtype=torch.long),
            'subword_spans': subword_spans,
            'subword_names': subword_names,
            'subword_relations': subword_relations
        }

def custom_collate_fn(batch):
    batch_out = {}
    for key in batch[0]:
        if isinstance(batch[0][key], torch.Tensor):
            batch_out[key] = torch.stack([item[key] for item in batch])
        else:
            batch_out[key] = [item[key] for item in batch]
    return batch_out
