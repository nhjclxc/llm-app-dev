


```shell
## 1️⃣ 初始化项目
uv init stage6-rag
cd stage6-rag
## 2️⃣ 创建虚拟环境
uv venv --python 3.12
## 3️⃣ 激活环境
# Windows 
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
## 4️⃣ 安装依赖
uv add pytest
# torch 相关
uv pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
uv add "transformers>=4.40,<5"
uv add datasets evaluate accelerate timm
## 5️⃣ 运行代码
uv run python main.py
## 6️⃣ 输出当前依赖
uv pip freeze > requirements.txt
## 锁定依赖
uv lock
## 安装依赖
uv add -r requirements.txt
```


