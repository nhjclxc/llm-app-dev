

# 与 FAISS、ChromaDB 等轻量级本地存储方案不同，Milvus 从设计之初就瞄准了生产环境。其采用云原生架构，具备高可用、高性能、易扩展的特性，能够处理十亿、百亿甚至更大规模的向量数据。
# 官网地址: https://milvus.io/
# GitHub: https://github.com/milvus-io/milvus


# 安装 milvus 程序（使用docker-compose部署）
# Linux: wget https://github.com/milvus-io/milvus/releases/download/v2.5.14/milvus-standalone-docker-compose.yml -O docker-compose.yml
# Windows: Invoke-WebRequest -Uri "https://github.com/milvus-io/milvus/releases/download/v2.5.14/milvus-standalone-docker-compose.yml" -OutFile "docker-compose.yml"
# 启动容器：docker compose up -d， 停止： docker compose down


"""
3.1 Collection (集合)
可以用一个图书馆的比喻来理解 Collection：
Collection (集合): 相当于一个图书馆，是所有数据的顶层容器。一个 Collection 可以包含多个 Partition，每个 Partition 可以包含多个 Entity。
Partition (分区): 相当于图书馆里的不同区域（如“小说区”、“科技区”），将数据物理隔离，让检索更高效。
Schema (模式): 相当于图书馆的图书卡片规则，定义了每本书（数据）必须登记哪些信息（字段）。
Entity (实体): 相当于一本具体的书，是数据本身。
Alias (别名): 相当于一个动态的推荐书单（如“本周精选”），它可以指向某个具体的 Collection，方便应用层调用，实现数据更新时的无缝切换。
Collection 是 Milvus 中最基本的数据组织单位，类似于关系型数据库中的一张**表 (Table)**。是我们存储、管理和查询向量及相关元数据的容器。所有的数据操作，如插入、删除、查询等，都是围绕 Collection 展开的。

3.1.1 Schema
在创建 Collection 之前，必须先定义它的 Schema。 Schema 规定了 Collection 的数据结构，定义了其中包含的所有字段 (Field) 及其属性。一个设计良好的 Schema 是能够保证数据一致性并提升查询性能。
3.1.2 Partition (分区)
Partition 是 Collection 内部的一个逻辑划分。每个 Collection 在创建时都会有一个名为 _default 的默认分区。我们可以根据业务需求创建更多的分区，将数据按特定规则（如类别、日期等）存入不同分区。
3.1.3 Alias (别名)
Alias (别名) 是为 Collection 提供的一个“昵称”。通过为一个 Collection 设置别名，我们可以在应用程序中使用这个别名来执行所有操作，而不是直接使用真实的 Collection 名称。
3.2 索引 (Index)
如果说 Collection 是 Milvus 的骨架，那么索引 (Index) 就是其加速检索的神经系统。从宏观上看，索引本身就是一种为了加速查询而设计的复杂数据结构。对向量数据创建索引后，Milvus 可以极大地提升向量相似性搜索的速度，代价是会占用额外的存储和内存资源。


"""

# milvus多模态实践
# 在本节中，我们将通过一个完整的示例，演示如何使用 Milvus 和 Visualized-BGE 模型构建一个端到端的图文多模态检索引擎。
# 4.1 初始化与工具定义

# 首先导入所有必需的库，定义好模型路径、数据目录等常量。为了代码的整洁和复用，将 Visualized-BGE 模型的加载和编码逻辑封装在一个 Encoder 类中，并定义了一个 visualize_results 函数用于后续的结果可视化。

import os
from tqdm import tqdm
from glob import glob
import torch
from visual_bge.modeling import Visualized_BGE
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType
import numpy as np



# 1. 初始化设置
MODEL_NAME = "BAAI/bge-base-en-v1.5"
MODEL_PATH = "../data/models/bge/Visualized_base_en_v1.5.pth"
DATA_DIR = "../data/C3"
COLLECTION_NAME = "multimodal_demo"
MILVUS_URI = "http://localhost:19530"


# 2. 定义工具 (编码器和可视化函数)

class Encoder:
    """编码器类，用于将图像和文本编码为向量。"""
    def __init__(self, model_name: str, model_weights_path: str):
        self.model = Visualized_BGE(model_name_bge=model_name, model_weight=model_weights_path)
        self.model.to("cpu")
        self.model.eval()

    def encode_query(self, image_path: str, text: str) -> list[float]:
        with torch.no_grad():
            # 返回的 embed 是 shape=(1, 768)
            embed = self.model.encode(image_path, text)
        #     因此在返回的时候返回第一个数据
        return embed.detach().cpu().numpy().astype(np.float32).reshape(-1).tolist()

    def encode_image(self, image_path: str) -> list[float]:
        with torch.no_grad():
            embed = self.model.encode(image=image_path)
        return embed.detach().cpu().numpy().astype(np.float32).reshape(-1).tolist()


# 4.2 创建 Collection, 即创建 milvus 向量数据库
# 这是与 Milvus 交互的开始。首先初始化 Milvus 客户端，然后定义 Collection 的 Schema，它规定了集合的数据结构。

# 3. 初始化客户端
print("--> 正在初始化编码器和Milvus客户端...")
encoder = Encoder(MODEL_NAME, MODEL_PATH)
milvus_client = MilvusClient(uri=MILVUS_URI)

# 创建 milvus 的 collection
print(f"正在创建 collection: {COLLECTION_NAME}")
if milvus_client.has_collection(COLLECTION_NAME):
    milvus_client.drop_collection(COLLECTION_NAME)
    print(f"已删除陈旧的 collection: {COLLECTION_NAME}")

image_list = glob(os.path.join(DATA_DIR, "dragon", "*.png"))
if not image_list:
    print(f"未找到任何图片数据")

# 获取嵌入维度
dim = len(encoder.encode_image(image_list[0]))

# 定义 collection 的 Schema 的字段
fields = [
    # 主键字段，同时设置自增
    FieldSchema("id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    # 嵌入向量字段
    FieldSchema("vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    # 元数据字段，这里存储图片路径
    FieldSchema("image_path", dtype=DataType.VARCHAR, max_length=512),
]

# 创建集合 Schema
schema = CollectionSchema(fields=fields, description="多模态图文检索")
print(f"schema 结构: {schema}")

# 创建集合
milvus_client.create_collection(collection_name=COLLECTION_NAME, schema=schema)
print(f"collection: {COLLECTION_NAME} 创建成功。")
print(f"collection 结构：{milvus_client.describe_collection(COLLECTION_NAME)}")


# 4.3 准备并插入数据
# 创建好 Collection 后，需要将数据填充进去。通过遍历指定目录下的所有图片，将它们逐一编码成向量，然后与图片路径一起组织成符合 Schema 结构的格式，最后批量插入到 Collection 中。
# 5. 准备并插入数据
print(f"\n--> 正在向 '{COLLECTION_NAME}' 插入数据")
data_to_insert: list[dict[str, list[float] | str]] = []
for image_path in tqdm(image_list, desc="生成图像嵌入过程"):
    embed = encoder.encode_image(image_path)
    data_to_insert.append({"vector": embed, "image_path": image_path})

if data_to_insert:
    result = milvus_client.insert(collection_name=COLLECTION_NAME, data=data_to_insert)
    print(f"成功插入 {result['insert_count']} 条数据。")
    print(result)

# 4.4 创建索引
# 为了实现快速检索，需要为向量字段创建索引。这里选择 HNSW 索引，它在召回率和查询性能之间有着很好的平衡。
# 创建索引后，必须调用 load_collection 将集合加载到内存中才能进行搜索。
# 必须调用 load_collection的理由：【【【类似于前面讲索引规则在milvus里面定义好了，调用create_index的时候就是按照规则构建好了索引，之后再调用load_collection就是把构建好的索引加载到内存中，便于查询】】】

# 6. 创建索引
print(f"\n--> 正在为 '{COLLECTION_NAME}' 创建索引")
param = milvus_client.prepare_index_params()
param.add_index(
    field_name="vector", # 向量所有字段名
    index_type="HNSW", # 索引类型
    metric_type="COSINE", # 向量相似度评估方法，使用cos相似度, 使用 COSINE 作为距离度量， COSINE 必须使用大写
    params={"M": 16, "efConstruction": 256}
)
milvus_client.create_index(collection_name=COLLECTION_NAME, index_params=param)
print("成功为向量字段创建 HNSW 索引。")
print("索引详情:")
print(milvus_client.describe_index(collection_name=COLLECTION_NAME, index_name="vector"))
milvus_client.load_collection(collection_name=COLLECTION_NAME)
print("已加载 Collection 到内存中。")
# state: 'Finished' 状态表明索引已成功构建。


# 4.5 执行多模态检索
# 这里通过定义一个包含图片和文本的组合查询，将其编码为查询向量，然后调用 search 方法在 Milvus 中执行近似最近邻搜索。
# 7. 执行多模态检索
print(f"\n--> 正在 '{COLLECTION_NAME}' 中执行检索")

query_image = os.path.join(DATA_DIR, "dragon", "query.png")
# query_text = "一条龙"
query_text = ""
query_vector = encoder.encode_query(query_image, query_text)

# search 是一个批量查询方法，因此输入参数data必须是list[list[float]]形式，同理此时的返回值也变成了list[list[dict]]
results = milvus_client.search(
    collection_name=COLLECTION_NAME,
    data=[query_vector],
    limit=5,
    output_fields=["image_path"],
    # ef: 搜索时的节点遍历深度，值越大召回率越高但耗时越长
    search_params={"metric_type": "COSINE", "params": {"ef": 128}}
)[0]


retrieved_images = []
print("检索结果:")
for i, hit in enumerate(results):
    print(f"  Top {i+1}: ID={hit['id']}, 距离={hit['distance']:.4f}, 路径='{hit['entity']['image_path']}'")
    retrieved_images.append(hit['entity']['image_path'])




# 1、定义嵌入向量
# 2、MilvusClient 代理类
#   2.1 构建 field
#   2.2 创建 schema
#   2.3 创建 collection
# 3、加载数据并insert到milvus
# 4、创建 index，并将创建好的index数据加载到内存
# 5、读取检索图文
# 6、调用search方法进行搜索

# 以下将按上述6步继续结构化实现



