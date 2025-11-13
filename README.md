# -RAG-
基于 Qwen开源大模型的轻量级智能客服系统，支持 消费级显卡 本项目实现了完整的 RAG（检索增强生成）Pipeline： 1. 使用 **Sentence-BERT + FAISS** 构建本地知识库 2. 通过 **8-bit/4-bit 量化** 加载大语言模型（LLM） 3. 动态检索相关文档并生成精准回答 4. 提供 **Tkinter GUI** 或 **命令行** 交互界面  核心特性 **低显存运行**：支持 8-bit（BitsAndBytes）或 4-bit QLoRA **本地知识库**：支持 `.txt` 文件自动构建向量索引
