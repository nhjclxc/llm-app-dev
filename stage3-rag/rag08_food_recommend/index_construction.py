

# 索引构建模块
# 索引构建模块的核心任务是将文本块转换为向量表示，并构建高效的检索索引。这里选择之前一直使用的BGE-small-zh-v1.5作为嵌入模型，并使用FAISS作为向量数据库来存储和检索向量。
# 为了提升系统启动速度，实现索引缓存机制。首次构建后会将FAISS索引保存到本地，后续启动时直接加载已有索引，可以将启动时间从几分钟缩短到几秒钟。
# https://github.com/datawhalechina/all-in-rag/blob/main/code/C8/rag_modules/index_construction.py

class IndexConstructionModule:
    """索引构建模块 - 负责向量化和索引构建"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5",
                 index_save_path: str = "../data/output/vector_index"):
        # 嵌入模型名称
        self.model_name = model_name
        # 索引保存路径
        self.index_save_path = index_save_path
        # 嵌入模型
        self.embeddings = None
        # faiss 索引库实例对象
        self.vectorstore = None
        # 创建嵌入模型
        self.setup_embeddings()

    def setup_embeddings(self):
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            # model_kwargs={'device': 'mps'},
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )


