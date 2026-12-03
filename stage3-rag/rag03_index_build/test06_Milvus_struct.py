import dataclasses
import os
from glob import glob


import numpy as np
import torch
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType
from tqdm import tqdm

from visual_bge.modeling import Visualized_BGE


# 1、定义嵌入向量
# 2、MilvusClient 代理类
#   2.1 构建 field
#   2.2 创建 schema
#   2.3 创建 collection
# 3、加载数据
# 4、将数据insert到milvus
# 5、创建 index，并将创建好的index数据加载到内存
# 6、读取检索图文
# 7、调用search方法进行搜索
# 8、释放资源


# 0. 初始化设置
MODEL_NAME = "BAAI/bge-base-en-v1.5"
MODEL_PATH = "../data/models/bge/Visualized_base_en_v1.5.pth"
DATA_DIR = "../data/C3"
COLLECTION_NAME = "multimodal_demo_struct"
MILVUS_URI = "http://localhost:19530"


# 1、定义嵌入向量
class Visualized_BGE_Encoder():
    def __init__(self, model_name: str, model_weights_path: str):
        self.model = Visualized_BGE(model_name_bge=model_name, model_weight=model_weights_path)
        self.model.to("cpu")
        self.model.eval()

    @torch.inference_mode()
    def embed_documents(self, image: str, text: str) -> list[float]:
        """ 图文搜索 """
        with torch.no_grad():
            embedding = self.model.encode(image=image, text=text)
        return self.__norm(embedding)

    @torch.inference_mode()
    def embed_image(self, image: str) -> list[float]:
        """ 单图搜索 """
        with torch.no_grad():
            embedding = self.model.encode(image=image)
        return self.__norm(embedding)

    @torch.inference_mode()
    def embed_text(self, text: str) -> list[float]:
        """ 文本搜索 """
        with torch.no_grad():
            embedding = self.model.encode(text=text)
        return self.__norm(embedding)

    def __norm(self, embedding: torch.Tensor) -> list[float]:
        embedding = embedding.detach().cpu().numpy().astype(np.float32).reshape(-1)

        # L2正则
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.tolist()

embedding_model_dim = 768


@dataclasses.dataclass
class SearchItem():
    top: int
    id: int
    distance: float
    image_path: str

# 2、MilvusClient 代理类
class MilvusClientProxy():
    """ MilvusClient 代理类 """
    def __init__(self, uri: str, collection_name: str, embedding_model: Visualized_BGE_Encoder, embedding_model_dim: int = 768):
        self.uri = uri
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_model_dim = embedding_model_dim
        self.client = MilvusClient(uri=uri)
        self.__build_collection()

    def __build_collection(self):
        #   2.1 构建 field
        fields = [
            # 主键字段，同时设置自增
            FieldSchema("id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            # 嵌入向量字段
            FieldSchema("vector", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_model_dim),
            # 元数据字段，这里存储图片路径
            FieldSchema("image_path", dtype=DataType.VARCHAR, max_length=512),
        ]
        print(f"fields 创建成功。")

        #   2.2 创建 schema
        schema = CollectionSchema(fields=fields, description="多模态图文检索")
        print(f"schema 创建成功。")

        #   2.3 创建 collection
        # 创建 collection 之前先检查当前 milvus 服务中是否存在陈旧的同名 collection，有的话必须先删除原来的再创建新的，否则会查到原来加入的数据
        if self.client.has_collection(self.collection_name):
            print(f"发现同名陈旧的 collection：{self.collection_name}")
            self.client.drop_collection(self.collection_name)
            print(f"同名陈旧的 collection：{self.collection_name} 删除完成")

        self.client.create_collection(collection_name=self.collection_name, schema=schema)
        print(f"collection: {self.collection_name} 创建成功。")

    def load_data(self, file_path_list: list[str]):
        """ 加载数据 """
        if not file_path_list:
            raise RuntimeError("数据列表不能为空")

        #  构建元数据
        data_to_insert: list[dict[str, list[float] | str]] = []
        for file_path in tqdm(file_path_list, desc="加载数据"):
            file_path = os.path.abspath(file_path)
            vector = self.embedding_model.embed_image(image=file_path)
            data_to_insert.append({"vector": vector, "image_path": file_path})

        # 将数据保存到 milvus
        result = self.client.insert(collection_name=self.collection_name, data=data_to_insert)
        print(f"成功插入 {result['insert_count']} 条数据。")

        # 数据保存成功了之后直接创建索引
        self.__build_index()

    def __build_index(self):
        # 5、创建 index，并将创建好的index数据加载到内存

        params = self.client.prepare_index_params()
        params.add_index(
            field_name="vector",
            index_type="HNSW",
            metric_type="COSINE", # 这里必须使用大写
            # 以下是 HNSW 引擎的优化参数
            params={"M": 16, "efConstruction": 256}
        )

        self.client.create_index(collection_name=self.collection_name, index_params=params)

        # 重新加载索引数据到内存中
        self.client.load_collection(collection_name=self.collection_name)
        print("已加载 Collection 到内存中。")

    def search(self, query_embeddings: list[float], top_k:int =5) -> list[SearchItem]:

        # search 是一个批量查询方法，因此输入参数data必须是list[list[float]]形式，同理此时的返回值也变成了list[list[dict]]
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embeddings],
            limit=top_k,
            output_fields=["image_path"],
            # ef: 搜索时的节点遍历深度，值越大召回率越高但耗时越长
            search_params={"metric_type": "COSINE", "params": {"ef": 128}}
        )[0]

        retrieved_images:list[SearchItem] = []
        print("检索结果:")
        for i, hit in enumerate(results):
            # hit：{'id': 470840741129031118, 'distance': 1.0, 'entity': {'image_path': '../data/C3/dragon/query.png'}}
            print(f"  Top {i + 1}: ID={hit['id']}, 距离={hit['distance']:.4f}, 路径='{hit['entity']['image_path']}'")
            retrieved_images.append(SearchItem(top=i+1, id=hit['id'], distance=hit['distance'], image_path=hit['entity']['image_path']))

        return retrieved_images

    def close(self):
        """ 关闭当前 milvus 持有的资源 """
        self.client.release_collection(collection_name=self.collection_name)
        print(f"已从内存中释放 Collection: '{self.collection_name}'")
        self.client.drop_collection(self.collection_name)
        print(f"已删除 Collection: '{self.collection_name}'")


    def show_collection_data(self):
        """查看 Collection 中实际存储的数据"""

        results = self.client.query(
            collection_name=self.collection_name,
            filter="id >= 0",
            output_fields=["id", "image_path"],
            limit=100
        )

        print(f"\nCollection 中的数据总数：{len(results)}")

        for item in results:
            print(
                f"ID={item['id']}, "
                f"image_path={item['image_path']}"
            )


def test_milvus_proxy():

    # 声明嵌入模型
    embedding_model = Visualized_BGE_Encoder(MODEL_NAME, MODEL_PATH)

    # 创建milvus客户端代理
    milvus_proxy = MilvusClientProxy(
        uri=MILVUS_URI, collection_name=COLLECTION_NAME, embedding_model=embedding_model, embedding_model_dim=embedding_model_dim
    )

    # 3、加载数据
    image_list = glob(os.path.join(DATA_DIR, "dragon", "*.png"))
    # # 排除查询图片
    # image_list = [path for path in image_list if os.path.basename(path) != "query.png"]
    milvus_proxy.load_data(image_list)

    # 6、读取检索图文
    query_image = "../data/C3/dragon/query.png"
    query_image = os.path.abspath(query_image)
    query_embedding = embedding_model.embed_image(image=query_image)

    results = milvus_proxy.search(query_embedding, top_k=5)
    for result in results:
        print(result)
        print("="*80)

    # 关闭资源
    milvus_proxy.close()

    ...

