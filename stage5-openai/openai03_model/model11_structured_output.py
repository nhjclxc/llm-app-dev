

# Structured outputs 结构化输出
# https://developers.openai.com/zh-Hans/api/docs/guides/structured-outputs?api-mode=responses

# OpenAI API 中有三个相关概念：
# 1. 普通文本输出（Text Output）：模型自由生成文本。
# 2. JSON Mode（JSON 模式）：要求模型输出合法 JSON，但不保证字段结构。
# 3. Structured Outputs（结构化输出）：要求模型输出符合指定 JSON Schema 的内容。

from core import model_helper

def test_text_output():

    client = model_helper.get_openai_client()
    response = client.responses.create(
        model=model_helper.model,
        input="提取以下信息：张三今年25岁，住在杭州。"
    )

    print(response.output_text)
    """
    - 姓名：张三
    - 年龄：25岁
    - 居住地：杭州
    """
    pass


def test_json_output():
    # json格式输出
    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        # 提示词必须加上 “请返回 JSON。” llm才能正常工作
        # E               openai.BadRequestError: Error code: 400 - <400> InternalError.Algo.InvalidParameter: 'messages' must contain the word 'json' in some form, to use 'text.format' of type 'json_object'.
        input="提取以下信息：张三今年25岁，住在杭州。请返回 JSON 数据。",
        text={
            'format': {
                'type': 'json_object'
            }
        }
    )

    print(response.output_text)
    # {"姓名":"张三","年龄":25,"城市":"杭州"}

    # 虽然要求模型要返回json数据，但 JSON Mode 不会保证模型一定返回 name、age、city 这三个字段，也不保证字段类型符合你的业务要求。

    pass



from pydantic import BaseModel, Field

class UserInfo(BaseModel):
    name: str = Field(description="用户姓名")
    # 加入 None 表示这个是一个可选值
    age: int | None = Field(default=None, description="用户年龄")
    city: str | None = Field(default=None, description="用户所在城市")


def test_structured_outputs():
    # 结构化输出，
    # Structured Outputs 不只是要求 JSON，而是进一步规定 JSON 的结构。
    # 必须先定义一个对应的class类来接收模型返回的数据
    # Structured Outputs（结构化输出）主要解决一个问题：如何让大模型按照开发者预先定义的数据结构返回结果，而不是每次返回格式不固定的自然语言。

    # 定义一个 Pydantic 类， 使用 Python 类定义数据结构，SDK 自动转换成 JSON Schema，并解析成 Python 对象。

    client = model_helper.get_openai_client()

    # prompt = "提取以下信息：张三今年25岁，住在杭州。"
    prompt = "提取以下信息：张三，住在杭州。"

    # responses.create()	创建模型响应
    # responses.parse()	创建响应，并按照 Pydantic 模型解析结构化输出
    response = client.responses.parse(
        model=model_helper.model,
        input=[
            {'role': 'system', 'content': "你是一个信息提取大师，将提取用户提示词里面给定的数据，注意：用户没给的数据不要胡乱生成，用户没有提供的信息，必须返回 null。"},
            {'role': 'user', 'content': prompt},
        ],
        text_format=UserInfo
    )

    # output_parsed 不是普通 JSON 字符串，而是已经解析好的 Pydantic 对象。
    user = response.output_parsed
    print(type(user))
    print(user.name)
    print(user.age)
    print(user.city)

    # 将 pydantic 对象转化为字典
    user_dict = user.model_dump()
    print(type(user_dict))
    print(user_dict)

    # 将 pydantic 转化为json数据
    user_json = user.model_dump_json()
    print(type(user_json))
    print(user_json)

    pass


