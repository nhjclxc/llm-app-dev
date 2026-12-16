
import json
from pathlib import Path
from typing import Any
from abc import ABC, abstractmethod

from unstructured.partition.pdf import partition_pdf
from unstructured.partition.md import partition_md
from unstructured.partition.docx import partition_docx


# uv add "unstructured[all-docs]"
# uv add "unstructured[pdf,md,docx]"
# https://docs.unstructured.io/，https://unstructured.readthedocs.io/en/latest/installation/full_installation.html


# 解析器抽象基类
class BaseParser(ABC):
    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.result: list[dict[str, Any]] = []
        self.tree_result: list[dict[str, Any]] = []

    @abstractmethod
    def parse(self, tree: bool = False) -> dict[str, Any] | list[dict[str, Any]]:
        ...

    def save_json(self, output_path: Path, tree: bool = False):

        # 创建父目录
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if tree and len(self.tree_result) == 0:
            self._build_tree()

        data = self.tree_result if tree else self.result

        # 写入 JSON 文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        print("数据已保存：", output_path)


    def _build_tree(self):

        # 第一步：构建所有节点
        nodes: dict[str, dict[str, Any]] = {}

        for element in self.result:
            item = {
                "id": element.get("id"),
                "type": element.get("type"),
                "text": element.get("text"),
                "metadata": element.get("metadata") or {},
                "sub": []
            }

            nodes[item["id"]] = item

        # 第二步：构建父子关系
        self.tree_result = []

        for node in nodes.values():
            parent_id = node["metadata"].get("parent_id")
            if parent_id and parent_id in nodes:
                # 有父节点的，加入父几点
                nodes[parent_id]["sub"].append(node)
            else:
                # 没有父节点的表示是最外一层了，直接放到结果集里面
                self.tree_result.append(node)

    def get_result(self, tree: bool = False):
        if tree:
            return self.tree_result
        return self.result


# 解析器工厂
class Parser(ABC):
    def __init__(self, file_path: Path):
        if not file_path.exists():
            raise FileNotFoundError(f"file [{file_path}] does not exist")

        self.file_path = file_path
        self.parser = self.get_parser(file_path.suffix.lower())

    def get_parser(self, suffix_type: str) -> BaseParser:
        parser_map = {
            ".pdf": PdfParser,
            ".md": MarkdownParser,
            ".docx": WordParser,
        }

        parser_class = parser_map.get(suffix_type)

        if parser_class is None:
            raise NotImplementedError(
                f"{suffix_type} 文件类型解析器暂不支持。"
            )

        return parser_class(self.file_path)

    def parse(self) -> dict[str, Any] | list[dict[str, Any]]:
        return self.parser.parse()

    def save_json(self, output_path: Path, tree: bool = False):
        return self.parser.save_json(output_path, tree)

    def get_result(self, tree: bool = False):
        return self.parser.get_result(tree)

# 解析器具体实现类
class PdfParser(BaseParser):
    def __init__(self, file_path: Path):
        super().__init__(file_path)

    def parse(self, tree: bool = False) -> dict[str, Any] | list[dict[str, Any]]:

        # "strategy=""hi_res"""	使用高分辨率版面分析
        # infer_table_structure=True	尝试识别表格的行列结构
        # elements = partition_pdf(filename=str(self.file_path), strategy="hi_res", infer_table_structure=True)
        elements = partition_pdf(filename=str(self.file_path))

        for element in elements:
            item = {
                "id": element.id,
                "type": element.category,
                "text": element.text,
                "metadata": element.metadata.to_dict()
            }

            if element.category == "Table":
                item['text'] = element.text + " : " + element.metadata.text_as_html

            self.result.append(item)

        if tree:
            self._build_tree()
            return self.tree_result

        return self.result

class MarkdownParser(BaseParser):
    def __init__(self, file_path: Path):
        super().__init__(file_path)

    def parse(self, tree: bool = False) -> dict[str, Any] | list[dict[str, Any]]:

        elements = partition_md(filename=str(self.file_path))

        for element in elements:
            item = {
                "id": element.id,
                "type": element.category,
                "text": element.text,
                "metadata": element.metadata.to_dict()
            }

            if element.category == "Table":
                item["table"] = element.metadata.text_as_html or ""

            self.result.append(item)

        if tree:
            self._build_tree()
            return self.tree_result

        return self.result


class WordParser(BaseParser):
    def __init__(self, file_path: Path):
        super().__init__(file_path)

    def parse(self, tree: bool = False) -> dict[str, Any] | list[dict[str, Any]]:

        # list[Element] 每一个元素一个值
        elements = partition_docx(str(self.file_path))

        for element in elements:
            # 处理普通文本
            item = {
                "id": element.id,
                "type": element.category,
                "text": element.text,
                "metadata": element.metadata.to_dict()
            }
            # 单独处理 Table 表格数据
            if element.category == "Table":
                item['table'] = element.metadata.text_as_html or ""

            self.result.append(item)

        if tree:
            self._build_tree()
            return self.tree_result

        return self.result


def test_pdf():

    filename = './../../data/paper.pdf'
    parser = Parser(Path(filename))
    parser.parse()
    parser.save_json(Path('./../../data/paper.json'))

    parser.save_json(Path('./../../data/tree/paper.json'), tree=True)


def test_docx():

    filename = './../../data/302.docx'
    parser = Parser(Path(filename))
    parser.parse()
    parser.save_json(Path('./../../data/302.json'))
    parser.save_json(Path('./../../data/tree/302.json'))



def test_md():

    filename = './../../data/test.md'
    parser = Parser(Path(filename))
    parser.parse()
    parser.save_json(Path('./../../data/test.json'))
    parser.save_json(Path('./....//data/tree/test.json'), tree=True)


