import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox
import threading
from core.rag_pipeline import generate_answer

class CustomerServiceApp:
    def __init__(self, root, model, tokenizer, knowledge_base, config):
        self.root = root
        self.model = model
        self.tokenizer = tokenizer
        self.knowledge_base = knowledge_base
        self.config = config

        self.root.title(config["gui"]["window_title"])
        self.root.geometry(config["gui"]["window_size"])

        # UI 组件（略，与你原代码类似）
        ...

    def _generate_in_bg(self, question):
        response = generate_answer(question, self.model, self.tokenizer, self.knowledge_base)
        self.root.after(0, self._update_ui, response)