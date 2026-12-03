import random
import uuid
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from llama_index.core.async_utils import chunks


# 数据准备模块
# 数据准备模块的核心是实现"小块检索，大块生成"的父子文本块架构。


class DataPreparationModule:
    """数据准备模块 - 负责数据加载、清洗和预处理"""

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.documents: List[Document] = []  # 父文档（完整食谱）
        self.chunks: List[Document] = []     # 子文档（按标题分割的小块）
        self.parent_child_map: Dict[str, str] = {}  # 子块ID -> 父文档ID的映射
        self.parent_doc_map: Dict[str, Document] = {} # parent_id -> doc 的映射，根据parent_id找对应的那个文档
        self.chunk_doc_map: Dict[str, Document] = {} # chunk_id -> doc 的映射，根据chunk_id找对应的那个文档

    # 2.2.1 批量加载Markdown文件
    def load_documents(self) -> List[Document]:
        """加载文档数据"""

        # 构建完整的 self.documents
        # 递归遍历 self.data_path 里面的所有 "*.md" 文件
        # 给文档的元数据里面分配 uuid作为 parent， doc_type标记为 "parent"

        source_data_path = Path(self.data_path)
        documents: List[Document] = []

        for data_file in source_data_path.rglob("*.md", case_sensitive=False):
            # 完整的读取每一个文档的所有内容
            with open(data_file, "r", encoding="utf-8") as f:
                content = f.read()

            # 分配一个 parent_id
            parent_id = str(uuid.uuid4())

            # 创建 document
            doc = Document(
                    page_content=content,
                    metadata={
                        "source": str(data_file),
                        "parent_id": parent_id,
                        "doc_type": "parent"
                    }
                )
            documents.append(doc)

        # 元数据增强
        for doc in documents:
            self._enhance_metadata(doc)


        self.documents = documents

        self.parent_doc_map = {
            str(doc.metadata["parent_id"]): doc
            for doc in self.documents
        }

        return documents

    def _enhance_metadata(self, doc: Document):
        """增强文档元数据"""
        file_path = Path(doc.metadata.get('source', ''))
        path_parts = file_path.parts

        # 提取菜品分类
        category_mapping = {
            'meat_dish': '荤菜', 'vegetable_dish': '素菜', 'soup': '汤品',
            'dessert': '甜品', 'breakfast': '早餐', 'staple': '主食',
            'aquatic': '水产', 'condiment': '调料', 'drink': '饮品'
        }

        # 从文件路径推断分类
        doc.metadata['category'] = '其他'
        for key, value in category_mapping.items():
            if doc.metadata.get(key, None) == value:
                doc.metadata['category'] = value
                break

        # 提取菜品名称
        doc.metadata['dish_name'] = file_path.stem

        # 分析难度等级
        content = doc.page_content
        if '★★★★★' in content:
            doc.metadata['difficulty'] = '非常困难'
        elif '★★★★' in content:
            doc.metadata['difficulty'] = '困难'
        elif '★★★' in content:
            doc.metadata['difficulty'] = '一般'
        elif '★★' in content:
            doc.metadata['difficulty'] = '简单'
        elif '★' in content:
            doc.metadata['difficulty'] = '入门'

    def chunk_documents(self) -> List[Document]:
        """使用Markdown标题分割器进行结构化分割"""
        if not self.documents:
            raise ValueError("请先加载文档")

        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "一级标题"), ("##", "二级标题"), ("###", "三级标题")],
            # 保留标题，便于理解上下文
            strip_headers=False
        )

        all_chunks: List[Document] = []

        for i, doc in enumerate(self.documents):
            # 按标题分割整个文档
            chunks = splitter.split_text(doc.page_content)

            parent_id = doc.metadata['parent_id']

            for index, chunk in enumerate(chunks):

                chunk_id = str(uuid.uuid4())

                # 从父文档继承一些元数据
                chunk.metadata.update(doc.metadata)
                # child 新的元数据
                chunk.metadata.update({
                        "parent_id": parent_id,
                        "doc_type": "child",
                        "batch_index": i,
                        "chunk_id": chunk_id,
                        "chunk_index": index,
                        "chunk_size": len(chunk.page_content),
                    })
                # 构建 child -> parent 的映射关系
                self.parent_child_map[chunk_id] = chunk_id
            all_chunks.extend(chunks)

        self.chunks = all_chunks

        self.chunk_doc_map = {
            chunk.metadata['chunk_id']: chunk
            for chunk in self.chunks
        }

        return all_chunks

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        """
        去除相同的 parent_id
        :param child_chunks:  子检索的数据.
        """
        # 当用户询问"xxx怎么做"时，可能会检索到同一道菜的多个子块, 而多个子块对应的parent文档又是同一个，因此这里需要将相同的parent_id去除，避免重复信息。

        parent_id_set = set()
        res_documents: List[Document] = []

        for chunk in child_chunks:
            parent_id = str(chunk.metadata['parent_id'])
            if parent_id not in parent_id_set:
                parent_id_set.add(parent_id)
                parent_doc = self.__get_parent_doc(parent_id)
                res_documents.append(parent_doc)

        return res_documents

    def __get_parent_doc(self, parent_id: str) -> Document:
        if parent_id not in self.parent_doc_map:
            raise RuntimeError(f"找不到父文档：{parent_id}")

        return self.parent_doc_map[parent_id]

    ...



def test1_load_documents():

    processor = DataPreparationModule("../data/HowToCook")

    documents = processor.load_documents()
    print(f"documents: {len(documents)}")

    ...


def test2_chunk_documents():

    processor = DataPreparationModule("../data/HowToCook")

    documents = processor.load_documents()
    print(f"documents: {len(documents)}")

    chunks = processor.chunk_documents()
    print(f"chunks: {len(chunks)}")

    ...

def test3_chunk_documents():

    processor = DataPreparationModule("../data/HowToCook")

    documents = processor.load_documents()
    print(f"documents: {len(documents)}")

    chunks = processor.chunk_documents()
    print(f"chunks: {len(chunks)}")

    # 随机取10个chunk_id
    random.seed(23)
    indices = [random.randint(0, len(chunks) - 1) for i in range(10)]
    random.shuffle(indices)
    print(indices)
    for index in indices[:5]:
        indices.append(index+1)
    print(indices)

    chunk_docs: List[Document] = []
    for index in indices:
        chunk_doc = processor.chunks[index]
        chunk_docs.append(chunk_doc)

    print(f"chunks: {len(chunk_docs)}")
    res_doc = processor.get_parent_documents(chunk_docs)
    print(f"res_doc: {len(res_doc)}")

    chunk_parent_ids = []
    for chunk_doc in chunk_docs:
        chunk_parent_ids.append(chunk_doc.metadata['parent_id'])

    parent_ids = []
    for doc in res_doc:
        parent_ids.append(doc.metadata['parent_id'])

    print(chunk_parent_ids)
    print(parent_ids)

    """
    documents: 394
    chunks: 2229
    [2171, 69, 1553, 533, 1256, 786, 342, 1187, 1466, 1735]
    [2171, 69, 1553, 533, 1256, 786, 342, 1187, 1466, 1735, 2172, 70, 1554, 534, 1257]
    chunks: 15
    res_doc: 11
    ['ae36c2aa-57aa-432e-b690-613c08fcb752', 'e436b9b6-7162-4276-adbb-08cc8031c7dd', 'bc9f839f-52c3-4482-8f63-4fcca8efb89b', '6e9420ae-a4dd-46fc-9fa4-4799fd358474', '61b607f1-8387-4f05-919b-0868886a4ef4', '8c767985-9861-4634-b5cb-9e2d67cca8d6', '70b30979-2208-44ff-8ae6-79015ea1cdd9', '445ca6bb-7e67-40a3-aac1-dd0dea1421c0', 'fc93d191-6991-4ef4-a576-56620031c51e', '68d16b58-bbd1-460b-a6dc-7752704e5b6a', 'ae36c2aa-57aa-432e-b690-613c08fcb752', 'e436b9b6-7162-4276-adbb-08cc8031c7dd', 'bc9f839f-52c3-4482-8f63-4fcca8efb89b', '644e2675-d2d1-4fe1-baec-aeaa85505193', '61b607f1-8387-4f05-919b-0868886a4ef4']
    ['ae36c2aa-57aa-432e-b690-613c08fcb752', 'e436b9b6-7162-4276-adbb-08cc8031c7dd', 'bc9f839f-52c3-4482-8f63-4fcca8efb89b', '6e9420ae-a4dd-46fc-9fa4-4799fd358474', '61b607f1-8387-4f05-919b-0868886a4ef4', '8c767985-9861-4634-b5cb-9e2d67cca8d6', '70b30979-2208-44ff-8ae6-79015ea1cdd9', '445ca6bb-7e67-40a3-aac1-dd0dea1421c0', 'fc93d191-6991-4ef4-a576-56620031c51e', '68d16b58-bbd1-460b-a6dc-7752704e5b6a', '644e2675-d2d1-4fe1-baec-aeaa85505193']
    """


