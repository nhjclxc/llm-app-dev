
# 多模态嵌入， https://datawhalechina.github.io/all-in-rag/#/chapter3/07_multimodal_embedding

# 在图文多模态领域，OpenAI 的 CLIP (Contrastive Language-Image Pre-training) 是一个很有影响力的模型，它为多模态嵌入定义了一个有效的范式。
# CLIP 的架构清晰简洁。它采用**双编码器架构 (Dual-Encoder Architecture)**，包含一个图像编码器和一个文本编码器，分别将图像和文本映射到同一个共享的向量空间中。

# bge-visualized-m3 的核心特性也可以概括为“M3”（主要继承自其文本底座 BGE-M3）：
# **多语言性 (Multi-Linguality)**：支持超过 100 种语言的文本表示，可用于跨语言的图文检索（文本侧）。
# **多功能性 (Multi-Functionality)**：在文本检索场景下，可按需求使用密集检索（Dense Retrieval）、多向量检索（Multi-Vector Retrieval）等不同范式。
# **多粒度性 (Multi-Granularity)**：文本侧可处理从短句到长达 8192 个 token 的长文档，覆盖更广泛的应用需求。
# 在技术架构上，bge-visualized-m3 会先用视觉编码器提取图像的 patch token，再将其映射到与文本同维度的“图像 token”，与文本 token 一起送入 BGE 的 Transformer 编码器进行联合建模，最终得到可用于图文检索的统一向量表示。

# Visualized-BGE 是 BAAI（北京智源人工智能研究院）开源的多模态 Embedding 模型。
# 它是在传统 BGE（BAAI General Embedding）文本向量模型的基础上，增加视觉特征编码能力，使模型能够将文本和图片转换成向量（Embedding），用于统一的多模态语义检索。
# 项目地址：https://github.com/FlagOpen/FlagEmbedding/tree/master/research/visual_bge
# 可以解决：图片 ──→ 图像编码器 ──→ 图像向量 的问题，这样就可以让文本和图片在同一个语义向量空间中进行相似度计算。
# 应用范围例如：
# - 用文字搜索图片。
# - 用图片搜索图片。
# - 用文字搜索包含相似语义的其他图片。
# - 在 RAG 中同时检索文本和图片。


# 步骤1：安装 visual_bge 模块
# 多模态嵌入要安装 visual_bge 模块，必须通过下载源码的方式来使用
# cd /stage3-rag
# git clone https://github.com/FlagOpen/FlagEmbedding.git
# touch ./FlagEmbedding/research/visual_bge/visual_bge/__init__.py
# uv pip install -e ./FlagEmbedding/research/visual_bge
# 将 ./FlagEmbedding/research/visual_bge 目标标记为”资源根“，之后在pycharm里面就有代码提示了
# 卸载：uv pip uninstall visual-bge

"""
验证安装

uv run python -c "
import importlib.util

print('Module spec:', importlib.util.find_spec('visual_bge'))

from visual_bge.modeling import Visualized_BGE

print('Import success:', Visualized_BGE)
"

Module spec: ModuleSpec(name='visual_bge', loader=<_frozen_importlib_external.SourceFileLoader object at 0x10284b110>, origin='/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/FlagEmbedding/research/visual_bge/visual_bge/__init__.py', submodule_search_locations=['/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/FlagEmbedding/research/visual_bge/visual_bge'])
/Users/lxc20250729/lxc/code/llm-app-dev/stage3-rag/.venv/lib/python3.12/site-packages/timm/models/layers/__init__.py:49: FutureWarning: Importing from timm.models.layers is deprecated, please import via timm.layers
  warnings.warn(f"Importing from {__name__} is deprecated, please import via timm.layers", FutureWarning)
Import success: <class 'visual_bge.modeling.Visualized_BGE'>

"""

# 步骤2：下载模型权重
# # 运行模型下载脚本
# python download_model.py


import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from visual_bge.modeling import Visualized_BGE

# 加载多模态嵌入模型
model = Visualized_BGE(
    model_name_bge="BAAI/bge-base-en-v1.5",
    model_weight="../data/models/bge/Visualized_base_en_v1.5.pth"
)

# 开启评估模式
model.eval()
# 禁止梯度传播
with torch.no_grad():
    # 获取每一个输入端嵌入编码
    # image 用于传入需要进行向量化的图片。得到的返回值就是图片对应的嵌入向量
    # text 用于传入需要进行向量化的文本。得到的返回值就是文本对应的嵌入向量
    # image 和 text 同时使用，此时模型会同时提取： - 图片中的视觉特征。 - 文本中的语义特征。 然后融合两种模态的信息，生成一个多模态 Embedding。此时可以通过图片找文本，也可以通过文本找图片
    text_emb = model.encode(text="datawhale开源组织的logo")
    img_emb_1 = model.encode(image="../data/C3/imgs/datawhale01.png")
    multi_emb_1 = model.encode(image="../data/C3/imgs/datawhale01.png", text="datawhale开源组织的logo")
    img_emb_2 = model.encode(image="../data/C3/imgs/datawhale02.png")
    multi_emb_2 = model.encode(image="../data/C3/imgs/datawhale02.png", text="datawhale开源组织的logo")
#     Visualized_BGE的 encode中的image和text参数分别是什么作用？

# 计算相似度
sim_1 = img_emb_1 @ img_emb_2.T
sim_2 = img_emb_1 @ multi_emb_1.T
sim_3 = text_emb @ multi_emb_1.T
sim_4 = multi_emb_1 @ multi_emb_2.T

print("=== 相似度计算结果 ===")
print(f"纯图像 vs 纯图像: {sim_1}")
print(f"图文结合1 vs 纯图像: {sim_2}")
print(f"图文结合1 vs 纯文本: {sim_3}")
print(f"图文结合1 vs 图文结合2: {sim_4}")


def test_Visualized_BGE():
    # 实现动物图片搜索的简单示例

    # 加载多模态嵌入模型
    model = Visualized_BGE(
        model_name_bge="BAAI/bge-base-en-v1.5",
        model_weight="../data/models/bge/Visualized_base_en_v1.5.pth"
    )

    # 编码图片或文字
    model.eval()
    with torch.no_grad():
        # ../data/rag03/visual_bge_dataset/
        cat01_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat01.png")
        cat02_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat02.png")
        cat03_embed = model.encode(image="../data/rag03/visual_bge_dataset/cat/cat03.png")

        dog01_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog01.png")
        dog02_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog02.png")
        dog03_embed = model.encode(image="../data/rag03/visual_bge_dataset/dog/dog03.png")

        panda01_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda01.png")
        panda02_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda02.png")
        panda03_embed = model.encode(image="../data/rag03/visual_bge_dataset/panda/panda03.png")

    # 计算相似度
    cat_cat_sim = cat01_embed @ cat02_embed.T
    cat_dog_sim = cat01_embed @ dog01_embed.T
    print(f"cat_cat_sim: {cat_cat_sim}")
    print(f"cat_dog_sim: {cat_dog_sim}")

    # 通过一个猫的图片搜索猫




    ...