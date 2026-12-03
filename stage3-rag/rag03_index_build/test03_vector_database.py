import json
from pathlib import Path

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


import numpy as np
import torch
import faiss


def get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

def test_Visualized_BGE_faiss():
    # 实现图片搜索的简单示例

    device = get_device()
    # 加载多模态嵌入模型
    model = Visualized_BGE(
        model_name_bge="BAAI/bge-base-en-v1.5",
        # model_name_bge="BAAI/bge-base-zh-v1.5",
        model_weight="../data/models/bge/Visualized_base_en_v1.5.pth"
    )

    embedding_set = []
    # 编码图片或文字
    model.eval()
    with torch.no_grad():
        cat01_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat01.png")
        cat02_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat02.png")
        cat03_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat03.png")

        dog01_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog01.png", text="一只可爱的小狗dog")
        dog02_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog02.png")
        dog03_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog03.png")

        panda01_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda01.png", text="一只可爱的小熊panda")
        panda02_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda02.png")
        panda03_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda03.png")

        # FAISS 使用 float32
        embedding_set.append(cat01_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(cat02_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(cat03_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(dog01_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(dog02_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(dog03_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(panda01_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(panda02_embed.detach().cpu().numpy().astype(np.float32))
        embedding_set.append(panda03_embed.detach().cpu().numpy().astype(np.float32))

    # 构建图片数据的元数据
    metadata_set:list[dict[str, str]] = []
    metadata_set.extend([{ "category": "cat", "image_path": f"../data/rag03/visual_bge_dataset/cat/cat0{i+1}.png", "filename": f"cat0{i+1}.png" } for i in range(3)])
    metadata_set.extend([{ "category": "dog", "image_path": f"../data/rag03/visual_bge_dataset/dog/dog0{i+1}.png", "filename": f"dog0{i+1}.png" } for i in range(3)])
    metadata_set.extend([{ "category": "panda", "image_path": f"../data/rag03/visual_bge_dataset/panda/panda0{i+1}.png", "filename": f"panda0{i+1}.png" } for i in range(3)])

    # 创建向量数据库 faiss
    base_path = Path("../data/output/Visualized_BGE_faiss")
    INDEX_DIR = base_path / "vectors_db" # 向量数据库索引路径
    METADATA_PATH = base_path / "metadata.json" # 元数据路径
    INDEX_PATH = INDEX_DIR / "animal.index" # 索引数据库文件路径
    base_path.mkdir(parents=True, exist_ok=True) # 创建索引目录
    INDEX_DIR.mkdir(parents=True, exist_ok=True) # 创建索引目录

    # 创建 FAISS 内积索引
    faiss_index = faiss.IndexFlatIP(embedding_set[0].shape[1]) # 输入嵌入维度 embedding_set[0].shape=(1, 768)

    # 保存索引 单个保存
    for embedding in embedding_set:
        # L2 归一化
        faiss.normalize_L2(embedding)
        # 添加到 FAISS
        faiss_index.add(embedding)

    # # 保存索引 批量保存
    # # 将多个向量合并
    # embeddings = np.concatenate(embedding_set, axis=0)
    # # 统一归一化
    # faiss.normalize_L2(embeddings)
    # # 一次性添加到 FAISS
    # faiss_index.add(embeddings)

    # 保存 FAISS 索引
    faiss.write_index(
        faiss_index,
        str(INDEX_PATH)
    )

    # 保存图片元数据
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(
            metadata_set,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("FAISS 索引构建完成")
    print("向量数量:", faiss_index.ntotal)
    print("向量维度:", faiss_index.d)
    print("索引路径:", INDEX_PATH)


    # 通过一个猫的图片搜索猫
    image_path = "../data/rag03/visual_bge_dataset/cat/search_cat.png"

    # 生成查询图片向量
    query_embedding = model.encode(
        image=image_path
    ).detach().cpu().numpy().astype(np.float32)

    # FAISS Top-K 检索

    # 查询向量归一化
    faiss.normalize_L2(query_embedding)

    # 定义搜索多少个分数最高的图片
    tok_k = 6
    search_k = min(faiss_index.ntotal, tok_k) # 有可能索引数据库中的数据小于查询的tok_k所以这里去一个较小的值

    scores, indices = faiss_index.search(query_embedding, search_k)

    # 构建返回结果集
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        item = metadata_set[idx]

        results.append({
            "image_path": item["image_path"],
            "category": item["category"],
            "filename": item["filename"],
            "score": float(score)
        })

    for result in results:
        print(result)

    """
{'image_path': '../data/rag03/visual_bge_dataset/cat/cat02.png', 'category': 'cat', 'filename': 'cat02.png', 'score': 0.8366568088531494}
{'image_path': '../data/rag03/visual_bge_dataset/cat/cat01.png', 'category': 'cat', 'filename': 'cat01.png', 'score': 0.8151010274887085}
{'image_path': '../data/rag03/visual_bge_dataset/cat/cat03.png', 'category': 'cat', 'filename': 'cat03.png', 'score': 0.8130159378051758}
{'image_path': '../data/rag03/visual_bge_dataset/panda/panda03.png', 'category': 'panda', 'filename': 'panda03.png', 'score': 0.5290597081184387}
{'image_path': '../data/rag03/visual_bge_dataset/panda/panda02.png', 'category': 'panda', 'filename': 'panda02.png', 'score': 0.4845765233039856}
{'image_path': '../data/rag03/visual_bge_dataset/dog/dog02.png', 'category': 'dog', 'filename': 'dog02.png', 'score': 0.48411107063293457}
    """

    ...



"""
langchain_community.vectorstores.FAISS 完全可以实现图片向量数据的检索，但需要注意：LangChain 的 FAISS.from_documents() 本身并不负责图片编码，你需要先使用 Visualized-BGE 将图片转换为向量，再通过 LangChain 的 Embedding 接口接入 FAISS。



"""


# 实现图片搜索的简单示例, 使用 langchain 封装的 FAISS 来实现
"""
1、整体实现思路

1.1 图片数据集
cat01.png、dog01.png、panda01.png ...

1.2 Visualized-BGE
model.encode(image=image_path)

1.3 自定义 Embedding 适配器
将图片向量接入 LangChain Embeddings 接口

1.4 LangChain FAISS
FAISS.from_documents()

1.5 图片向量检索
返回图片路径、类别、相似度

"""

from langchain_core.embeddings import Embeddings
from visual_bge.modeling import Visualized_BGE
from langchain_community.vectorstores.faiss import DistanceStrategy

def build_documents() -> list[Document]:
    """ 构建文档 """
    documents: list[Document] = []

    def build(category: str) -> list[Document]:
        result = []
        for i in range(3):
            filename = f"{category}0{i + 1}.png"
            image_path = Path(
                f"../data/rag03/visual_bge_dataset/{category}/{filename}"
            ).resolve()

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            result.append(
                Document(
                    ### page_content 这里必须构建图片的绝对路径，否则在 faiss里面的embedding模型的 embed_documents() 和 embed_query()查询对比的过程中就会找不到文件了
                    page_content=str(image_path),
                    metadata={
                        "category": category,
                        "image_path": str(image_path),
                        "filename": filename
                    }
                )
            )

        return result

    for category in ["cat", "dog", "panda"]:
        documents.extend(build(category))

    print(f"文档构建完成：{len(documents)}")

    return documents

class VisualizedBGEEmbeddings(Embeddings):
    """
    构建视觉嵌入模型
        实现 langchain 的 Embeddings，以便于当前类能够无缝接入 langchain
    """
    def __init__(self, model_name: str, model_weight_path: str):
        # model_name_bge="BAAI/bge-base-en-v1.5",
        # model_weight="../data/models/bge/Visualized_base_en_v1.5.pth"
        self.visual_model = Visualized_BGE(model_name_bge=model_name, model_weight=model_weight_path)
        self.visual_model.to("cpu")
        self.visual_model.eval()

    @torch.inference_mode()
    def embed_documents(self, image_paths: list[str]) -> list[list[float]]:
        """ 将图片路径列表转换为向量列表。 一般是在初始化向量数据库的使用批量 """
        embeddings = []
        for image_path in image_paths:
            embedding = self.visual_model.encode(image=image_path)
            embedding = embedding.detach().cpu().numpy().astype(np.float32).reshape(-1)

            # 对嵌入向量执行归一化
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            embeddings.append(embedding.tolist())

        return embeddings

    @torch.inference_mode()
    def embed_query(self, text: str) -> list[float]:
        """ 将单张查询图片转换为向量。一般是在图片查询的时候使用 """
        return self.embed_documents([text])[0]

    @torch.inference_mode()
    def embed_text(self, text: str) -> list[float]:
        embedding = self.visual_model.encode(text=text)
        embedding = embedding.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.tolist()

    ...

class Visualized_BGE_FAISS():
    """ 构建视觉模型向量数据库 """
    def __init__(self, documents: list[Document], embedding_model: VisualizedBGEEmbeddings, load_path: str = ""):
        self.embedding_model = embedding_model
        self.vector_store: FAISS | None = None

        if len(documents) > 0:
            # MAX_INNER_PRODUCT 它表示使用内积作为相似度计算方式。
            self.vector_store = FAISS.from_documents(documents=documents, embedding=embedding_model, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

            print("图片向量数据库创建成功")

        elif Path(load_path).exists():
            """ 加载本地向量数据库 """
            self.vector_store = FAISS.load_local(
                load_path,
                embeddings=self.embedding_model,
                allow_dangerous_deserialization=True
            )
            print("向量数据库加载完成")
        else:
            raise RuntimeError("初始化 Visualized_BGE_FAISS 失败")

        print("向量数量:", self.vector_store.index.ntotal)
        print("向量维度:", self.vector_store.index.d)

    def save_local(self, save_path: str):
        """ 保存向量数据库到本地 """
        self.vector_store.save_local(save_path)

    def search(self, query_image: str, top_k: int=5, exclude_self: bool = False):
        if self.vector_store is None:
            raise RuntimeError("请先初始化或加载向量数据库")

        # 实际查询的 top_k 要取传入的 top_k 和文档数量的较小值
        total = self.vector_store.index.ntotal
        top_k = min(top_k, total)

        # 如果需要排除自身，先多检索一个结果
        search_k = min(
            total,
            top_k + 1 if exclude_self else top_k
        )

        # [ (Document(...), score), ]
        query_results = self.vector_store.similarity_search_with_score(query=query_image, k=search_k)

        results:list[dict[str,  str | int | float]] = []
        for rank, (doc, score) in enumerate(query_results, start=1):
            image_path  =doc.metadata["image_path"]

            # 排除查询图片自身
            if exclude_self and image_path == query_image:
                continue

            results.append({
                "rank": rank,
                "score": score,
                "category": doc.metadata["category"],
                "image_path": image_path,
                "filename": doc.metadata["filename"],
            })

            if len(results) >= top_k:
                break

        return results

    def search_text(self, text: str, top_k: int = 5):
        """ 以文搜图 """
        if self.vector_store is None:
            raise RuntimeError("请先初始化或加载向量数据库")

        # 实际查询的 top_k 要取传入的 top_k 和文档数量的较小值
        total = self.vector_store.index.ntotal
        top_k = min(top_k, total)

        # 文本嵌入向量
        query_embedding = self.embedding_model.embed_text(text=text)

        # 向量相似度匹配
        query_results = self.vector_store.similarity_search_with_score_by_vector(embedding=query_embedding, k=top_k)

        results:list[dict[str,  str | int | float]] = []
        for rank, (doc, score) in enumerate(query_results, start=1):
            image_path  =doc.metadata["image_path"]

            results.append({
                "rank": rank,
                "score": score,
                "category": doc.metadata["category"],
                "image_path": image_path,
                "filename": doc.metadata["filename"],
            })

            if len(results) >= top_k:
                break

        return results

def test_Visualized_BGE_FAISS_build():
    # 先测试 向量数据库到构建

    # 构建所有文档
    documents = build_documents()

    # 初始化图片模型
    visual_model = VisualizedBGEEmbeddings(model_name="BAAI/bge-base-en-v1.5", model_weight_path="../data/models/bge/Visualized_base_en_v1.5.pth")

    # 创建向量数据库
    vector_store = Visualized_BGE_FAISS(documents=documents, embedding_model=visual_model)

    # 将向量数据库保存起来
    save_path = "../data/output/Visualized_BGE_faiss2"
    vector_store.save_local(save_path=save_path)

    print("向量数据库初始化完成")

    ...

def test_Visualized_BGE_FAISS_query():
    # 接着测试向量数据库到加载和查询

    # 初始化图片模型
    visual_model = VisualizedBGEEmbeddings(model_name="BAAI/bge-base-en-v1.5", model_weight_path="../data/models/bge/Visualized_base_en_v1.5.pth")

    # 创建向量数据库
    # 重新加载向量数据库
    save_path = "../data/output/Visualized_BGE_faiss2"
    vector_store = Visualized_BGE_FAISS(documents=[], embedding_model=visual_model, load_path=save_path)

    # 通过一个猫的图片搜索猫
    image_path = "../data/rag03/visual_bge_dataset/cat/search_cat.png"

    results = vector_store.search(image_path, top_k=5)
    for result in results:
        print(result)
        print("="*80)

"""
{'rank': 1, 'score': np.float32(0.8366568), 'category': 'cat', 'image_path': '../data/rag03/visual_bge_dataset/cat/cat02.png', 'filename': 'cat02.png'}
================================================================================
{'rank': 2, 'score': np.float32(0.81510115), 'category': 'cat', 'image_path': '../data/rag03/visual_bge_dataset/cat/cat01.png', 'filename': 'cat01.png'}
================================================================================
{'rank': 3, 'score': np.float32(0.81301594), 'category': 'cat', 'image_path': '../data/rag03/visual_bge_dataset/cat/cat03.png', 'filename': 'cat03.png'}
================================================================================
{'rank': 4, 'score': np.float32(0.58108807), 'category': 'dog', 'image_path': '../data/rag03/visual_bge_dataset/dog/dog01.png', 'filename': 'dog01.png'}
================================================================================
{'rank': 5, 'score': np.float32(0.5290597), 'category': 'panda', 'image_path': '../data/rag03/visual_bge_dataset/panda/panda03.png', 'filename': 'panda03.png'}
================================================================================
"""


def test_Visualized_BGE_FAISS_query_text():
    # 接着测试向量数据库到加载和查询

    # 初始化图片模型
    visual_model = VisualizedBGEEmbeddings(model_name="BAAI/bge-base-en-v1.5", model_weight_path="../data/models/bge/Visualized_base_en_v1.5.pth")

    # 创建向量数据库
    # 重新加载向量数据库
    save_path = "../data/output/Visualized_BGE_faiss2"
    vector_store = Visualized_BGE_FAISS(documents=[], embedding_model=visual_model, load_path=save_path)

    # 以文搜图
    texts = [
        "A cute panda eating bamboo",
        "A cute cat sitting on the grass",
        "A golden retriever running in the park",
        "A giant panda eating bamboo",
        "A cute dog sitting on the windows",
    ]
    for query_text in texts:
        print(f"Query: {query_text}")
        results = vector_store.search_text(text=query_text, top_k=5)
        for result in results:
            print(result)
        print("="*80)

"""
PASSED   [100%]向量数据库加载完成
向量数量: 9
向量维度: 768
Query: A cute panda eating bamboo
{'rank': 1, 'score': np.float32(0.6250024), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda02.png', 'filename': 'panda02.png'}
{'rank': 2, 'score': np.float32(0.6167865), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda01.png', 'filename': 'panda01.png'}
{'rank': 3, 'score': np.float32(0.59572613), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda03.png', 'filename': 'panda03.png'}
{'rank': 4, 'score': np.float32(0.42023215), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog03.png', 'filename': 'dog03.png'}
{'rank': 5, 'score': np.float32(0.38632736), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog02.png', 'filename': 'dog02.png'}
================================================================================
Query: A cute cat sitting on the grass
{'rank': 1, 'score': np.float32(0.5817856), 'category': 'cat', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/cat/cat01.png', 'filename': 'cat01.png'}
{'rank': 2, 'score': np.float32(0.53307796), 'category': 'cat', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/cat/cat02.png', 'filename': 'cat02.png'}
{'rank': 3, 'score': np.float32(0.5202115), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog03.png', 'filename': 'dog03.png'}
{'rank': 4, 'score': np.float32(0.48990235), 'category': 'cat', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/cat/cat03.png', 'filename': 'cat03.png'}
{'rank': 5, 'score': np.float32(0.48431957), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog01.png', 'filename': 'dog01.png'}
================================================================================
Query: A golden retriever running in the park
{'rank': 1, 'score': np.float32(0.6573123), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog02.png', 'filename': 'dog02.png'}
{'rank': 2, 'score': np.float32(0.54793036), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog01.png', 'filename': 'dog01.png'}
{'rank': 3, 'score': np.float32(0.541558), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog03.png', 'filename': 'dog03.png'}
{'rank': 4, 'score': np.float32(0.38241014), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda01.png', 'filename': 'panda01.png'}
{'rank': 5, 'score': np.float32(0.38178986), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda02.png', 'filename': 'panda02.png'}
================================================================================
Query: A giant panda eating bamboo
{'rank': 1, 'score': np.float32(0.6478348), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda02.png', 'filename': 'panda02.png'}
{'rank': 2, 'score': np.float32(0.6398543), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda01.png', 'filename': 'panda01.png'}
{'rank': 3, 'score': np.float32(0.6204516), 'category': 'panda', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/panda/panda03.png', 'filename': 'panda03.png'}
{'rank': 4, 'score': np.float32(0.3673479), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog03.png', 'filename': 'dog03.png'}
{'rank': 5, 'score': np.float32(0.3602557), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog01.png', 'filename': 'dog01.png'}
================================================================================
Query: A cute dog sitting on the windows
{'rank': 1, 'score': np.float32(0.6022816), 'category': 'cat', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/cat/cat01.png', 'filename': 'cat01.png'}
{'rank': 2, 'score': np.float32(0.5411469), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog03.png', 'filename': 'dog03.png'}
{'rank': 3, 'score': np.float32(0.53945583), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog01.png', 'filename': 'dog01.png'}
{'rank': 4, 'score': np.float32(0.48707414), 'category': 'dog', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/dog/dog02.png', 'filename': 'dog02.png'}
{'rank': 5, 'score': np.float32(0.4766379), 'category': 'cat', 'image_path': '/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/data/rag03/visual_bge_dataset/cat/cat02.png', 'filename': 'cat02.png'}
================================================================================
"""