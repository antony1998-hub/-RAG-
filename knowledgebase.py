import os
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

def load_documents(file_path: str) -> List[str]:
    if not os.path.exists(file_path):
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read().strip()
        return [block.strip() for block in text.split('\n\n') if block.strip()]

class KnowledgeBase:
    def __init__(self, doc_file: str, embedding_model_name: str):
        self.docs = load_documents(doc_file)
        if not self.docs:
            raise ValueError(f"知识库文件为空: {doc_file}")

        print("正在加载 embedding 模型...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        if torch.cuda.is_available():
            self.embedding_model = self.embedding_model.to('cuda')

        print("正在构建 FAISS 索引...")
        embeddings = self.embedding_model.encode(self.docs, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype(np.float32))
        print(f"知识库构建完成 ({len(self.docs)} 个段落)")

    def retrieve(self, query: str, top_k: int = 1) -> List[str]:
        query_vec = self.embedding_model.encode([query], convert_to_numpy=True).astype(np.float32)
        _, indices = self.index.search(query_vec, top_k)
        return [self.docs[i] for i in indices[0] if i < len(self.docs)]