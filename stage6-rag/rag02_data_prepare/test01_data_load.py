

# 数据加载
# https://datawhalechina.github.io/all-in-rag/#/chapter2/04_data_load

# 当前主流RAG文档加载器
# 工具名称	        特点	                            适用场景        	性能表现
# PyMuPDF4LLM	    PDF→Markdown转换，OCR+表格识别	科研文献、技术手册	开源免费，GPU加速
# TextLoader	    基础文本文件加载	                纯文本处理	轻量高效
# DirectoryLoader	批量目录文件处理	                混合格式文档库	支持多格式扩展
# Unstructured	    多格式文档解析	                PDF、Word、HTML等	统一接口，智能解析
# FireCrawlLoader	网页内容抓取	                    在线文档、新闻	实时内容获取
# LlamaParse	    深度PDF结构解析	                法律合同、学术论文	解析精度高，商业API
# Docling	        模块化企业级解析	                企业合同、报告	IBM生态兼容
# Marker	        PDF→Markdown，GPU加速	        科研文献、书籍	专注PDF转换
# MinerU	        多模态集成解析	                学术文献、财务报表	集成LayoutLMv3+YOLOv8


# Unstructured：https://docs.unstructured.io/open-source/introduction/overview

# Unstructured 能够识别和分类以下文档元素 ：https://docs.unstructured.io/open-source/concepts/document-elements
#
# 元素类型	描述
# Title	文档标题
# NarrativeText	由多个完整句子组成的正文文本，不包括标题、页眉、页脚和说明文字
# ListItem	列表项，属于列表的正文文本元素
# Table	表格
# Image	图像元数据
# Formula	公式
# Address	物理地址
# EmailAddress	邮箱地址
# FigureCaption	图片标题/说明文字
# Header	文档页眉
# Footer	文档页脚
# CodeSnippet	代码片段
# PageBreak	页面分隔符
# PageNumber	页码
# UncategorizedText	未分类的自由文本
# CompositeElement	分块处理时产生的复合元素*



# 使用原始的 Unstructured
# 原始代码：https://github.com/datawhalechina/all-in-rag/blob/main/code/C2/01_unstructured_example.py
# unstructured 原始文档加载库，所有支持的类型"csv", "doc", "docx", "epub", "image", "md", "msg", "odt", "org", "pdf", "ppt", "pptx", "rtf", "rst", "tsv", "xlsx"
# 安装所有文档解析器：uv add "unstructured[all-docs]"
# 安装指定的稳定解析器：uv add "unstructured[pdf,docx,md]"

from collections import Counter
from unstructured.partition.auto import partition

def test_native_unstructured_data_load():
    # PDF文件路径
    pdf_path = "../data/rag02/rag.pdf"
    # filename: 文档文件路径，支持本地文件路径；
    # content_type: 可选参数，指定MIME类型（如"application/pdf"），可绕过自动文件类型检测；
    # file: 可选参数，文件对象，与 filename 二选一使用；
    # url: 可选参数，远程文档 URL，支持直接处理网络文档；
    # include_page_breaks: 布尔值，是否在输出中包含页面分隔符；
    # strategy: 处理策略，可选 "auto"、"fast"、"hi_res" 等；
    # encoding: 文本编码格式，默认自动检测。
    elements = partition(filename=pdf_path, content_type="application/pdf") # , languages=["ch", "en"]
    # print(elements)

    print(f"Number of elements: {len(elements)}, Number of chars: {sum(len(str(ele)) for ele in elements)}")

    # 统计元素类型
    types = Counter(e.category for e in elements)
    print(f"元素类型：{dict(types)}")
    print("="*80)

    # 显示所有元素
    for index, ele in enumerate(elements):
        print(f"Element {index}, {ele.category}: {ele}")
        print("="*80)

# 原始的 partition 使用专门的 partition_pdf 来解析pdf文件数据
from unstructured.partition.pdf import partition_pdf
def test_unstructured_pdf():
    # 要提前安装 poppler，brew install poppler

    path = f"../data/rag02/rag.pdf"
    elements = partition_pdf(path, content_type="application/pdf", strategy="hi_res", language="zh")
    print(f"hi_res Number of elements: {len(elements)}, Number of chars: {sum(len(str(ele)) for ele in elements)}")
    print("="*80)
    elements = partition_pdf(path, content_type="application/pdf", strategy="ocr_only", language="zh")
    print(f"ocr_only Number of elements: {len(elements)}, Number of chars: {sum(len(str(ele)) for ele in elements)}")


# 使用 Langchain 封装的 Unstructured 即 UnstructuredXXXLoader
from langchain_community.document_loaders import UnstructuredPDFLoader
def test_langchain_unstructured_data_load():
    pdf_path = "../data/rag02/rag.pdf"
    loader = UnstructuredPDFLoader(pdf_path)
    docs = loader.load()
    print(f"Number of elements: {len(docs)}, Number of chars: {sum(len(str(ele)) for ele in docs)}")


    types = Counter( ele.type for ele in docs)
    print(f"types: {dict(types)}")

    ...