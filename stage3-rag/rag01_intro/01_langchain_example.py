import os
from datetime import time

# hugging face镜像设置，如果国内环境无法使用启用该设置
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


from core import model_helper

###
# 基于 langchain 的 RAG 实现步骤：数据准备 -> 索引构建 -> 检索优化 -> 生成集成
###


# 3.1 初始化设置
model_name = model_helper.model_chat
api_key = model_helper.qwen_api_key
base_url = model_helper.base_url

embedding_name = "BAAI/bge-small-zh-v1.5"

markdown_path = "../data/rag01/easy-rl-chapter1.md"

# 3.2 数据准备
# 加载本地markdown文件, 使用TextLoader加载该文件作为知识源。
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()

# 文本分块
text_splitter = RecursiveCharacterTextSplitter()
chunks = text_splitter.split_documents(docs)

# 3.3 索引构建
# 中文嵌入模型
embeddings = HuggingFaceEmbeddings(
    model_name=embedding_name,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 构建向量存储: 将分割后的文本块 (texts) 通过初始化好的嵌入模型转换为向量表示，然后使用InMemoryVectorStore将这些向量及其对应的原始文本内容添加进去，从而在内存中构建出一个向量索引。
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(chunks)

# 3.4 查询与检索
# 提示词模板
prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知：“抱歉，我无法根据提供的上下文找到相关信息来回答此问题。”

上下文:
{context}

问题: {question}

回答:"""
                                          )

# 配置大语言模型: 初始化 ChatOpenAI 客户端
llm = ChatOpenAI(
    model=model_name,
    temperature=0.7,
    max_tokens=4096,
    api_key=api_key,
    base_url=base_url
)


# 用户查询
question = "文中举了哪些例子？"

# 在向量存储中查询相关文档
retrieved_docs = vectorstore.similarity_search(question, k=3)
docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

# 调用LLM生成答案并输出: 将用户问题 (question) 和先前准备好的上下文 (docs_content) 格式化到提示模板中，然后调用invoke方法获取生成的答案。
# answer = llm.invoke(prompt.format(question=question, context=docs_content))
# print(answer)
# print("="*90)
# print(answer.content)

# 流式输出数据
import time
start_time = time.perf_counter()
print(f"任务创建：{start_time:.6f}")
stream = llm.stream(prompt.format(question=question, context=docs_content))
print(f"开始迭代：{time.perf_counter() - start_time:.6f} 秒")
flag = False
for item in stream:
    if not flag:
        print(f"first token：{time.perf_counter() - start_time:.6f} 秒")
        flag = True
    print(item.content, end="", flush=True)

print(f"运行耗时：{time.perf_counter() - start_time:.6f} 秒")