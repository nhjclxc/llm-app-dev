
# uv add chromadb
# uv add faiss-cpu


from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
import chromadb

def get_embedding(device: str = "cpu") -> HuggingFaceEmbeddings:
    """
        device = "cpu", "mps", "cuda"
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )
    return embeddings


def test_vector_database1_chromadb():
    # 1.准备嵌入模型
    embedding_model = get_embedding(device="mps")

    # 2. 创建 ChromaDB 持久化客户端
    chromadb_path = "../data/output/chromadb"
    client = chromadb.PersistentClient(path=chromadb_path)

    # 3. 创建 Collection, 类似于返回或创建一个数据库
    collection = client.get_or_create_collection(
        name="rag_documents",
        metadata={"hnsw:space": "cosine"}
    )

    # 4.准备示例文档
    documents = [
        "Python 是一种高级编程语言，具有简洁易读的语法。",
        "PyTorch 是一个开源的深度学习框架。",
        "TensorFlow 是 Google 开发的机器学习框架。",
        "LangChain 是用于开发大语言模型应用的框架。",
        "RAG 是检索增强生成技术，可以结合外部知识库回答问题。",
        "Embedding 可以将文本转换为高维稠密向量。",
        "ChromaDB 是一个开源的向量数据库。",
        "FAISS 是 Facebook AI Research 开发的向量检索库。"
    ]
    # 构建文档的id和元数据列表
    ids = [f"doc{i}" for i in range(len(documents))]
    metadatas = [
        {"category": "python"},
        {"category": "deep_learning"},
        {"category": "deep_learning"},
        {"category": "llm"},
        {"category": "rag"},
        {"category": "embedding"},
        {"category": "vector_db"},
        {"category": "vector_db"}
    ]

    # 5. 将文档转化为 embeds
    doc_embeddings = embedding_model.embed_documents(documents)

    # 6. 保存文档到向量数据库
    collection.upsert(
        ids=ids,
        embeddings=doc_embeddings,
        metadatas=metadatas,
        documents=documents,
    )

    print("文档数量:", collection.count())

    # 7. 文本查询
    query_text = "什么是向量数据库"
    query_embedding = embedding_model.embed_query(query_text)

    # 8. 向量相似度检索
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    # 9. 输出检索结果
    for i in range(len(results["ids"][0])):
        print(f"\n排名: {i + 1}")
        print("ID:", results["ids"][0][i])
        print("Document:", results["documents"][0][i])
        print("Metadata:", results["metadatas"][0][i])

        distance = results["distances"][0][i]
        print("Cosine distance:", distance)
        print("Cosine similarity:", 1 - distance)

    ...



def test_vector_database2_faiss():
    # 1.准备嵌入模型 和 示例文档
    embeddings = get_embedding(device="mps")
    # 准备示例文档
    texts = [
        "Python 是一种高级编程语言，具有简洁易读的语法。",
        "PyTorch 是一个开源的深度学习框架。",
        "TensorFlow 是 Google 开发的机器学习框架。",
        "LangChain 是用于开发大语言模型应用的框架。",
        "RAG 是检索增强生成技术，可以结合外部知识库回答问题。",
        "Embedding 可以将文本转换为高维稠密向量。",
        "ChromaDB 是一个开源的向量数据库。",
        "FAISS 是 Facebook AI Research 开发的向量检索库。"
    ]
    docs = [Document(page_content=text) for text in texts]

    # 2. 创建向量存储库
    # 从输入的 Document 对象列表中提取出纯文本内容 (page_content) 和元数据 (metadata)。
    vector_store = FAISS.from_documents(documents=docs, embedding=embeddings)
    # 保存本地
    local_db_folder = "../data/output/faiss_vectors_db"
    vector_store.save_local(local_db_folder)
    print(f"FAISS index has been saved to {local_db_folder}")

    # 3. 加载索引并执行查询
    loaded_vector_store = FAISS.load_local(local_db_folder, embeddings, allow_dangerous_deserialization=True)

    query = "FAISS是做什么的？"
    res = loaded_vector_store.similarity_search(query, k=1)
    for doc in res:
        print(doc.page_content)
        print(doc.metadata)
        print("="*80)


    ...



