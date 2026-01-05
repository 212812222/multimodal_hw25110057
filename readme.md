# 本地多模态 AI 文献与图像管理助手

一个基于 **多模态大模型 + 向量数据库** 的本地 AI 助手，用于对本地论文（PDF）与图片资源进行**语义级管理与跨模态检索**。项目支持完全本地运行，兼顾隐私性、可解释性与工程完整性，适合作为多模态 AI / 大模型课程项目与实践示例。

---

## ✨ 项目特性

* 📄 **论文语义搜索**：支持使用自然语言问题检索本地 PDF 文献
* 🖼 **以文搜图（跨模态检索）**：通过自然语言描述搜索本地图片
* 🧠 **图像语义理解**：基于 BLIP2 自动生成图像描述（Image Caption）
* 🔗 **多模型协同**：Sentence-BERT + CLIP + BLIP2 + ChromaDB
* 🌐 **Web 可视化 Demo**：基于 Streamlit 的本地交互式界面
* 🔒 **完全本地运行**：无需云端 API，保障数据隐私

---

## 🏗 系统架构概览

系统采用模块化设计，不同模型各司其职，通过统一的向量空间完成协作：

```
用户查询（文本）
        ↓
   CLIP 文本编码
        ↓
   向量数据库（ChromaDB）
        ↓
┌───────────────┬────────────────┐
│ 论文文本向量  │ 图像向量（CLIP）│
│ Sentence-BERT │ + BLIP2 Caption │
└───────────────┴────────────────┘
```

其中，图像在入库阶段首先通过 **BLIP2（Salesforce/blip2-flan-t5-xl）** 生成语义描述，用于增强图像的可解释性。

---

## 📁 项目结构

```text
local_ai_agent/
├── main.py                # 命令行入口
├── app.py                 # Streamlit Web Demo
├── requirements.txt
├── utils/
│   ├── embedder.py        # Sentence-BERT 文本嵌入
│   ├── image_embedder.py  # CLIP 图像 / 文本编码
│   ├── image_captioner.py # BLIP2 图像描述生成
│   └── pdf_utils.py       # PDF 文本解析
├── data/
│   ├── papers/            # PDF 论文目录
│   └── images/            # 图像目录
└── vectordb/              # ChromaDB 向量数据
```

---

## ⚙️ 环境配置

### 1️⃣ 基本环境

* Python >= 3.8
* 操作系统：Windows / Linux / macOS
* （可选）NVIDIA GPU 用于加速 BLIP2 推理

### 2️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

---

## 🚀 使用方法

### 一、论文语义搜索

#### 1️⃣ 添加论文到向量库

```bash
python main.py add_paper data/papers/xxx.pdf --topics "NLP,Transformer"
```

#### 2️⃣ 使用自然语言搜索论文

```bash
python main.py search_paper "Transformer 的核心思想是什么"
```

---

### 二、图像索引与以文搜图

#### 1️⃣ 建立图像索引（首次运行）

```bash
python main.py index_images
```

该过程将：

* 使用 **BLIP2** 自动生成图像描述；
* 使用 **CLIP Image Encoder** 生成图像向量；
* 将向量与描述存入 ChromaDB。

#### 2️⃣ 以文搜图

```bash
python main.py search_image "beijing skyline"
```

---

## 🌐 Web Demo（推荐）

项目提供基于 Streamlit 的本地 Web 界面，便于交互式演示。

### 启动方式

```bash
streamlit run app.py
```

浏览器将自动打开：

```
http://localhost:8501
```

支持功能：

* 论文语义搜索
* 以文搜图
* 图像 + 自动生成语义描述展示

---

## 🧠 核心模型说明

| 模块   | 使用模型                   | 作用            |
| ---- | ---------------------- | ------------- |
| 文本嵌入 | Sentence-BERT (MiniLM) | 论文与问题语义表示     |
| 图像编码 | CLIP (ViT-B/32)        | 图像 / 文本统一向量空间 |
| 图像描述 | BLIP2 (flan-t5-xl)     | 图像语义理解与描述生成   |
| 向量存储 | ChromaDB               | 高维向量相似度检索     |

---

## 📊 实验与效果概述

实验结果表明：

* 系统能够在无需关键词匹配的情况下准确检索相关论文；
* 在抽象语义描述下，以文搜图结果具有良好稳定性；
* BLIP2 图像描述可对图像进行自动描述。

详细实验设计与结果分析请参见课程报告文档。

---

## 📝 项目总结

本项目完整实现了一个本地多模态 AI 系统，从模型选择、工程实现到实验验证均形成闭环，展示了多模态大模型在实际应用场景中的工程化落地方式。

该项目可作为：

* 多模态 AI / 大模型课程作业
* 本地个人知识库系统原型
* 向量检索与多模态系统学习示例

---

## 📌 备注

* 本项目默认在本地运行，不依赖任何云端 API；
* 若首次修改向量维度配置，请清空 `vectordb/` 目录后重新索引；
* 推荐在 README 配合课程报告一并提交。

---

如有进一步扩展需求，欢迎在此基础上继续完善 🚀
