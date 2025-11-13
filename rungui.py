import yaml
import os
from pathlib import Path
from core.model_loader import load_llm
from core.knowledge_base import KnowledgeBase
from gui.app import CustomerServiceApp
import tkinter as tk

CONFIG_PATH = Path("config/config.yaml")

if __name__ == "__main__":
    if not CONFIG_PATH.exists():
        print("请先创建 config/config.yaml")
        exit(1)

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # 加载模型
    model, tokenizer = load_llm(
        config["model"]["name_or_path"],
        config["model"]["quantization"],
        config["model"]["trust_remote_code"]
    )

    # 加载知识库
    kb = KnowledgeBase(
        config["knowledge_base"]["file_path"],
        config["knowledge_base"]["embedding_model"]
    )

    # 启动 GUI
    root = tk.Tk()
    app = CustomerServiceApp(root, model, tokenizer, kb, config)
    root.mainloop()