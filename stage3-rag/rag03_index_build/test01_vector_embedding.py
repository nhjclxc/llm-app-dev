import torch
# 什么是 Embedding
# 向量嵌入（Embedding）是一种将真实世界中复杂、高维的数据对象（如文本、图像、音频、视频等）转换为数学上易于处理的、低维、稠密的连续数值向量的技术。
# 想象一下，我们将每一个词、每一段话、每一张图片都放在一个巨大的多维空间里，并给它一个独一无二的坐标。这个坐标就是一个向量，它“嵌入”了原始数据的所有关键信息。这个过程，就是 Embedding。


# RAG 的“检索”环节通常以基于 Embedding 的语义搜索为核心。通用流程如下：
# （1）离线索引构建：将知识库内文档切分后，使用 Embedding 模型将每个文档块（Chunk）转换为向量，存入专门的向量数据库中。
# （2）在线查询检索：当用户提出问题时，使用同一个 Embedding 模型将用户的问题也转换为一个向量。
# （3）相似度计算：在向量数据库中，计算“问题向量”与所有“文档块向量”的相似度。
# （4）召回上下文：选取相似度最高的 Top-K 个文档块，作为补充的上下文信息，与原始问题一同送给大语言模型（LLM）生成最终答案。





#  以下演示两个文本嵌入之后计算相似度

from langchain_community.embeddings import HuggingFaceEmbeddings
import torch.nn.functional as F

def test_embeddings():

    # 加载嵌入模型
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        # model_kwargs={'device': 'mps'},
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    text1 = "学习agent开发"
    embed1 = embeddings.embed_query(text1)
    print(len(embed1))
    text2 = "agent开发学习"
    embed2 = embeddings.embed_query(text2)
    print(len(embed2))
    text3 = "大语言模型llm是什么"
    embed3 = embeddings.embed_query(text3)
    print(len(embed3))

    print(f"cos(embed1, embed2): ", F.cosine_similarity(torch.tensor(embed1), torch.tensor(embed2), dim=0).item())
    print(f"cos(embed1, embed3): ", F.cosine_similarity(torch.tensor(embed1), torch.tensor(embed3), dim=0).item())
    print(f"cos(embed2, embed3): ", F.cosine_similarity(torch.tensor(embed2), torch.tensor(embed3), dim=0).item())


