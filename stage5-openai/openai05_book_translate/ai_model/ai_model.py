#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/14 22:13
# Module    : ai_model.py
# explain   : 实现一个 AIModel 对象

from abc import abstractmethod
from pathlib import Path

from openai import OpenAI

from core import model_helper


class BaseAIModel(object):
    def __init__(self, base_url, api_key, model):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.client = None
    @abstractmethod
    def translate(self, src_content: str) -> (str, bool):
        """ 第一个返回值是表示翻译之后的内容，第二个返回值表示本次翻译是否成功 """
        pass
    @abstractmethod
    def translate_net_file(self, file_url: str) -> (str, bool):
        """ 翻译网络文件 """
        pass
    @abstractmethod
    def translate_local(self, file_path: Path) -> (str, bool):
        """ 翻译本地文件 """
        pass


class OpenAIAIModel(BaseAIModel):

    # 准备系统提示词
    system_prompt = """
    你是一名专业的双语翻译专家。

    翻译规则：
    1. 如果输入文本或文件主要使用中文，则翻译为英文。
    2. 如果输入文本或文件主要使用其他语言，则翻译为中文。
    3. 忠实于原文，准确传达原文的语义、语气和上下文。
    4. 保留原文的段落结构、标题、列表、Markdown 格式和特殊符号。
    5. 对专业术语、技术名词和专有名词进行准确翻译。

    输出要求：
    1. 只输出翻译后的内容。
    2. 不要输出翻译说明、前言、总结或其他无关内容。
    3. 不要重复原文。
    """

    def __init__(self, base_url, api_key, model):
        super(OpenAIAIModel, self).__init__(base_url, api_key, model)
        # 初始化 openai 的客户端
        self.client = OpenAI(
            # 客户端请求持有的 Key
            api_key=api_key,
            # 请求将发送到哪个 API 根地址
            base_url=base_url,
            # 客户端级默认超时
            timeout=30.0 * 30,
            # 控制 SDK 层面的自动重试次数。
            max_retries=3,
        )

    def translate(self, src_content: str) -> (str, bool):
        response = self.client.responses.create(
            model=self.model,
            input=[
                {'role': 'system', 'content':  OpenAIAIModel.system_prompt},
                {
                    'role': 'user',
                    'content': f'请翻译以下内容：\n\n{src_content}'
                }
            ]
        )

        return response.output_text, True

    def translate_net_file(self, file_url: str) -> (str, bool):
        # https://papers.neurips.cc/paper/7181-attention-is-all-you-need.pdf
        # https://arxiv.org/pdf/1706.03762

        # 处理请求大模型供应商错误的情况
        ...

        response = self.client.responses.create(
            model=self.model,
            input=[
                {'role': 'system', 'content': OpenAIAIModel.system_prompt},
                {
                    'role': 'user',
                    'content': [
                        # {'type': 'input_text', 'text': '翻译这个文件的内容'},
                        {'type': 'input_file', 'file_url': file_url}
                    ]
                }
            ]
        )

        # print(response.output[0].content[0].text)
        return response.output[0].content[0].text, True

    def translate_local(self, file_path: Path) -> (str, bool):
        # 必须先将文件上传给模型，之后再拿着file_id调用大模型解析
        # https://papers.neurips.cc/paper/7181-attention-is-all-you-need.pdf
        # https://arxiv.org/pdf/1706.03762
        # 官方文档：https://developers.openai.com/api/docs/guides/file-inputs?api-mode=responses

        with open(file_path, 'rb') as f:
            uploaded_file = self.client.files.create(
                file=f,
                purpose="user_data"
            )
        file_id = uploaded_file.id
        print("上传成功：", uploaded_file.id)

        response = self.client.responses.create(
            model=self.model,
            input=[
                {'role': 'system', 'content': OpenAIAIModel.system_prompt},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'input_text', 'text': '翻译这个文件的内容'},
                        {'type': 'input_file', 'file_id': file_id}
                    ]
                }
            ]
        )

        # return response.output[0].content[0].text
        return response.output_text, True
from enum import Enum, auto

class AiModelType(Enum):
    OpenAI = auto()

# aimodel 的工厂类
class AIModel(object):
    model_map = {
        AiModelType.OpenAI: OpenAIAIModel,
    }
    def __init__(self, model_type: AiModelType, base_url, api_key, model):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.client = AIModel.model_map.get(model_type)(self.base_url, self.api_key, self.model)

    def translate(self, src_content: str) -> (str, bool):
        """ 第一个返回值是表示翻译之后的内容，第二个返回值表示本次翻译是否成功 """
        return self.client.translate(src_content)

    def translate_net_file(self, file_url: str) -> (str, bool):
        """ 翻译网络文件 """
        pass
    def translate_local(self, file_path: Path) -> (str, bool):
        """ 翻译本地文件 """


def test_ai_model():

    # 中文版：
    # 希望这些内容对你有所帮助！如果还有其他问题，随时欢迎继续交流。
    #
    # 英文版：
    # I hope this was helpful! Feel free to reach out if you have any other questions.

    openai_aimodel = OpenAIAIModel(model_helper.base_url, model_helper.api_key, model_helper.model)

    src_content = """
    I hope this was helpful! Feel free to reach out if you have any other questions.
    """

    translate_content, flag = openai_aimodel.translate(src_content)

    print(flag)
    print(translate_content)

    print("="*90)

    src_content2 = """
    希望这些内容对你有所帮助！如果还有其他问题，随时欢迎继续交流。
    """

    translate_content, flag = openai_aimodel.translate(src_content2)

    print(flag)
    print(translate_content)


    pass


def test_ai_model_file():

    openai_aimodel = OpenAIAIModel(model_helper.base_url, model_helper.api_key, model_helper.model)

    file_path = Path("./../../data/test.md")
    translate_content, flag = openai_aimodel.translate_local(file_path)

    print(flag)
    print(translate_content)

    pass



def test_ai_model_net_file():

    openai_aimodel = OpenAIAIModel(model_helper.base_url, model_helper.api_key, model_helper.model)

    file_url = "https://papers.neurips.cc/paper/7181-attention-is-all-you-need.pdf"
    file_url = "https://www.ipa-online.org/UserFiles/file/SampleAbstract.pdf"
    # The current model does not support PDF file input.
    translate_content, flag = openai_aimodel.translate_net_file(file_url)

    print(flag)
    print(translate_content)

    pass


