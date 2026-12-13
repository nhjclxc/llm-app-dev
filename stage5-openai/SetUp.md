


```shell
## 1️⃣ 初始化项目
uv init stage5-openai
cd stage5-openai
## 2️⃣ 创建虚拟环境
uv venv --python 3.11
## 3️⃣ 激活环境
# Windows 
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
## 4️⃣ 安装依赖
# jupyterlab，运行：python -m jupyterlab --notebook-dir=. --no-browser
uv add jupyterlab jupyter_nbextensions_configurator
# 基础包
uv add numpy pandas
# 测试包
uv add pytest
# 用于读取.env文件里面的key
uv add python-dotenv
# unstructured 原始文档加载库  
uv add "unstructured[all-docs]"
# torch 相关
uv pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
## openai 官方客户端，tiktoken 官方分词工具包
uv add openai tiktoken
uv add "transformers>=4.40,<5"
# 向量数据库
uv add langchain-chroma chromadb
uv add faiss-cpu
uv add pymilvus
## 5️⃣ 运行代码
uv run python main.py
## 6️⃣ 输出当前依赖
uv pip freeze > requirements.txt
## 锁定依赖
uv lock
## 安装依赖
uv add -r requirements.txt



```

将 all-in-rag 里面的数据复制到本地
cp -r all-in-rag/data/* llm-app-dev/stage5-openai/data


