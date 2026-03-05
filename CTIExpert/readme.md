# CTIExpert: 

> ⚠️ **Work In Progress (WIP)**
>
> **Notice:** The current repository contains the **unorganized, raw version** of the code used in our experiments. We are currently actively cleaning up the scripts, refactoring the codebase, and writing detailed documentation. A fully organized and easy-to-run version will be released soon. 

This repository contains the official implementation of **CTIExpert**, a novel framework for Cyber Threat Intelligence (CTI) relational triple extraction. 

## 🧩 Framework Modules

The raw code currently uploaded is divided into the following three core modules corresponding to our paper:

### 1. EDAM (Path A)
This module contains the code for the deep-learning-based extraction path. 
- **Current Status:** Raw scripts for training and inference using the BERT-BiLSTM-CRF architecture (and its variants).
- **Key Features:** External knowledge graph enhancement and sequence labeling.

### 2. RDRM (Path B)
This module contains the code for the Large Language Model (LLM) extraction path based on historical case reasoning.
- **Current Status:** Raw scripts for logical example retrieval (Top-$K$) and In-Context Learning (ICL) prompt execution.
- **Key Features:** Structured CTI ontology injection and relational reasoning.

### 3. DFAM (Arbitration Module)
This module contains the Dual-path Feedback Arbitration Module.
- **Current Status:** Scripts for resolving extraction conflicts between EDAM and RDRM outputs.
- **Key Features:** LLM-based hallucination filtering, context consistency checking, and final triple merging.

---

## 📅 TODO List
- [ ] Clean up and refactor EDAM training scripts.
- [ ] Modularize RDRM retrieval and LLM interaction pipelines.
- [ ] Standardize DFAM arbitration scripts.
- [ ] Provide `requirements.txt` and environment setup guide.
- [ ] Add a quick-start tutorial with sample CTI data.

*Thank you for your interest in our work! If you have any questions regarding the raw code, please feel free to open an issue.*# CTIExpert
