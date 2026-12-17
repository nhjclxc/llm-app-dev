


# 文本分块（Text Chunking）， https://datawhalechina.github.io/all-in-rag/#/chapter2/05_text_chunking
# 文本分块是构建 RAG 流程的关键步骤。它的原理是将加载后的长篇文档，切分成更小、更易于处理的单元。这些被切分出的【【文本块】】，是后续向量检索和模型处理的【【【基本单位】】】。

# 二、文本分块重要性
# 2.1 满足模型上下文限制
#   一是为了满足嵌入模型 (Embedding Model)的输入长度大小限制，如有512个token限制，超出最大token限制的文本将被截断导致数据丢失
#   二是为了满足大语言模型 (LLM): 负责根据检索到的上下文生成答案。LLM的上下文窗口限制
# 此外，块的大小并非越大越好，过大的块会严重影响RAG系统的性能。
# 嵌入过程信息会丢失，文本数据在经历：分词 -> 向量化 -> 池化 的过程中会导致数据丢失。


# 三、基础分块策略
# LangChain 提供了丰富且易于使用的文本分割器（Text Splitters），下面将介绍几种最核心的策略。
# 3.1 固定大小分块
# 3.2 递归字符分块
# 3.3 语义分块
# 3.4 基于文档结构的分块


# 3.1 固定大小分块，CharacterTextSplitter 使用 “\n\n” 来进行分块，"\n\n"内容超过一定大小后也会分割

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter

def test_text_splitter31():
    # 固定大小分块 CharacterTextSplitter

    # 加载数据
    file_path = "../data/C2/txt/蜂医.txt"
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    texts = loader.load()

    # 定义 文本分割器
    text_splitter = CharacterTextSplitter(
        chunk_size=200, # 每一个分块的大小为200个字符
        chunk_overlap=10 # 块与块之间的重叠大小为10个字符
    )

    # 使用文本分割器来分割加载进行的数据
    chunks = text_splitter.split_documents(texts)
    print(f"{len(chunks)} chunks")
    for index, chunk in enumerate(chunks[:3]):
        print(f" 第 {index} 个块大小 {len(chunk.page_content)}, 内容：{chunk.page_content}")
        print("="*80)

    # 这种方法的主要优势在于实现简单、处理速度快且计算开销小。劣势在于可能会在语义边界处切断文本，影响内容的完整性和连贯性。


# 3.2 递归字符分块
# RecursiveCharacterTextSplitter 分块器通过分隔符层级递归处理，相对与固定大小分块，改善了超长文本的处理效果。

from langchain.text_splitter import RecursiveCharacterTextSplitter

def test_text_splitter32():
    # 递归字符分块 RecursiveCharacterTextSplitter

    file_path = "../data/C2/txt/蜂医.txt"
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    texts = loader.load()

    spliter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "，", " ", ""],  # 分隔符优先级
        chunk_size=200, chunk_overlap=10
    )

    chunks = spliter.split_documents(texts)
    print(f"{len(chunks)} chunks")
    for index, chunk in enumerate(chunks[:3]):
        print(f" 第 {index} 个块大小 {len(chunk.page_content)}, 内容：{chunk.page_content}")
        print("=" * 80)

# 3.3 语义分块
# 语义分块（Semantic Chunking）是一种更智能的方法，这种方法不依赖于固定的字符数或预设的分隔符，而是尝试根据文本的语义内涵来切分。
# 其核心是：在语义主题发生显著变化的地方进行切分。这使得每个分块都具有高度的内部语义一致性。

from langchain_experimental.text_splitter import SemanticChunker
import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.embeddings import HuggingFaceEmbeddings

def test_text_splitter33():
    # 加载文档
    file_path = "../data/C2/txt/蜂医.txt"
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    texts = loader.load()

    # 加载嵌入模型
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        # model_kwargs={'device': 'mps'},
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # 定义分割器
    spliter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile"  # 断点识别方法
    )

    chunks = spliter.split_documents(texts)
    print(f"{len(chunks)} chunks")
    for index, chunk in enumerate(chunks[:3]):
        print(f" 第 {index} 个块大小 {len(chunk.page_content)}, 内容：{chunk.page_content}")
        print("=" * 80)
    ...



# 3.4 基于文档结构的分块
# 对于具有明确结构标记的文档格式（如Markdown、HTML、LaTex），可以利用这些标记来实现更智能、更符合逻辑的分割。
from langchain.text_splitter import MarkdownHeaderTextSplitter
def test_text_splitter34():
    # 先单独使用 MarkdownHeaderTextSplitter 来切割， 在搭配 RecursiveCharacterTextSplitter 来把大内容切小

    # 加载文档
    file_path = "../data/C2/PyTorch16_NLP03_embedding01_tradition.md"
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    texts = loader.load()
    print(f"{len(texts)} chunks") # 只有一个块

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "header 1"), ("##", "header 2"), ("###", "header 3")],
        strip_headers=False
    )
    chunks = splitter.split_text(texts[0].page_content)
    print(f"MarkdownHeaderTextSplitter chunks size: {len(chunks)} ")  # MarkdownHeaderTextSplitter chunks size: 39
    for index, chunk in enumerate(chunks[:3]):
        print(f" 第 {index} 个块大小 {len(chunk.page_content)}, 内容：{chunk.page_content}")
        print("=" * 80)
    # 第 0 个块大小 812, 内容：# NLP 传统文本表示：
    # 第 1 个块大小 660, 内容：## 1. 文本为什么需要向量表示
    # 第 2 个块大小 987, 内容：## 2. Token、词表和文档

    # 通过上面的输出可以看到，每一个chunk的内容过于长了，因此这里继续使用 RecursiveCharacterTextSplitter 来将大块切小
    recursive_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "，", " ", ""],  # 分隔符优先级
        length_function=len,
        chunk_size=500, chunk_overlap=50
    )
    docs = recursive_splitter.split_documents(chunks)
    print(f"RecursiveCharacterTextSplitter chunks size: {len(docs)} ") # RecursiveCharacterTextSplitter chunks size: 201
    for index, chunk in enumerate(docs[:3]):
        print(f" 第 {index} 个块大小 {len(chunk.page_content)}, 内容：{chunk}")
        print("=" * 80)
    # 第 0 个块大小 193, 内容：
    # 第 1 个块大小 145, 内容：
    # 第 2 个块大小 182, 内容：

    ...

# 其他分块策略

# Unstructured：基于文档元素的智能分块
# https://docs.unstructured.io/open-source/core-functionality/chunking
from unstructured.partition.md import partition_md
def test_other_splitter1():
    file_path = "../data/C2/PyTorch16_NLP03_embedding01_tradition.md"

    elements = partition_md(filename=file_path, language="zh", encoding="utf-8")
    print(f"{len(elements)} chunks")
    for index, chunk in enumerate(elements[:5]):
        print(f"娣 {index}, 长度： {len(chunk.text)}， 内容：{chunk.text}")
        print("=" * 80)

    ...



