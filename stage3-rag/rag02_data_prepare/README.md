
[第二章 数据准备 - 数据加载](https://datawhalechina.github.io/all-in-rag/#/chapter2/04_data_load)

[第二章 数据准备 - 文本分块](https://datawhalechina.github.io/all-in-rag/#/chapter2/05_text_chunking)




文档加载器在 RAG 的数据管道中一般需要完成三个核心任务，
- 一是解析不同格式的原始文档，将 PDF、Word、Markdown 等内容提取为可处理的纯文本，
- 二是在解析过程中同时抽取文档来源、页码、作者等关键信息作为元数据，
- 三是把文本和元数据整理成统一的数据结构，方便后续进行切分、向量化和入库，其整体流程与传统数据工程中的抽取、转换、加载相似，
目标都是把杂乱的原始文档清洗并对齐为适合检索和建模的标准化语料。














