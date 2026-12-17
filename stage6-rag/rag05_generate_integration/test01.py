import json
from typing import List

from langchain_core.output_parsers import PydanticOutputParser, JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field


from core import model_helper

# 从大语言模型（LLM）那里获得一段非结构化的文本在应用中常常不满足实际需求。为了实现更复杂的逻辑、与外部工具交互或以用户友好的方式展示数据，需要模型能够输出具有特定结构的数据，例如 JSON 或 XML。
# 本节将讨论实现格式化生成的几种主流方法，包括 LangChain、LlamaIndex 等框架内置的解决方案，不依赖框架的实现思路，以及一种更强大的技术——Function Calling。

# 二、格式化生成的实现方法
# 2.1 Output Parsers
# LangChain 提供了多种开箱即用的解析器，例如：
# StrOutputParser：最基础的输出解析器，它简单地将 LLM 的输出作为字符串返回。
# JsonOutputParser：可以解析包含嵌套结构和列表的复杂 JSON 字符串。
# PydanticOutputParser：通过与 Pydantic 模型结合，可以实现对输出格式最严格的定义和验证。



def test00_output_parser():

    # 演示不使用输出解析器的情况

    llm = model_helper.get_langchain_chat_openai_client()

    # 3. 创建提示模板，注入格式指令
    prompt = PromptTemplate(
        template="请根据以下文本提取信息。\n{text}\n",
        input_variables=["text"],
    )

    # 4. 创建处理链 (假定 llm 已被初始化)
    chain = prompt | llm

    # 5. 执行调用
    text = "张三今年30岁，他擅长Python和Go语言。"
    result = chain.invoke(input={"text": text})

    # 6. 打印结果
    # 返回的是langchain默认的消息对象，没有经过任何解析器处理，返回了很多用不到的冗余信息
    print(type(result)) # <class 'langchain_core.messages.ai.AIMessage'>
    print(result)
    #     content='提取信息如下：\n- 姓名：张三\n- 年龄：30岁\n- 技能/擅长语言：Python、Go' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 67, 'prompt_tokens': 49, 'total_tokens': 116, 'completion_tokens_details': {'accepted_prediction_tokens': None, 'audio_tokens': None, 'reasoning_tokens': 38, 'rejected_prediction_tokens': None, 'text_tokens': 28}, 'prompt_tokens_details': {'audio_tokens': None, 'cache_write_tokens': None, 'cached_tokens': 0, 'image_tokens': 0, 'text_tokens': 49}}, 'model_name': 'deepseek-v4.1-flash', 'system_fingerprint': None, 'id': 'chatcmpl-d4333046-9a38-91bf-8fd2-6af642e253f3', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='run--192243ca-c611-47f4-962a-c16edf66532f-0' usage_metadata={'input_tokens': 49, 'output_tokens': 67, 'total_tokens': 116, 'input_token_details': {'cache_read': 0}, 'output_token_details': {'reasoning': 38}}
    ...

def test01_output_parser_str():

    llm = model_helper.get_langchain_chat_openai_client()

    # 2. 基于 Pydantic 模型，创建解析器
    parser = StrOutputParser()

    # 3. 创建提示模板，注入格式指令
    prompt = PromptTemplate(
        template="请根据以下文本提取信息。\n{text}\n",
        input_variables=["text"],
    )

    # 4. 创建处理链 (假定 llm 已被初始化)
    chain = prompt | llm | parser

    # 5. 执行调用
    text = "张三今年30岁，他擅长Python和Go语言。"
    result = chain.invoke(input={"text": text})

    # 6. 打印结果
    print(type(result)) # <class 'str'>
    print(result)
    # {'name': '张三', 'age': 30, 'skills': ['Python', 'Go']}

    ...
def test02_output_parser_json():


    llm = model_helper.get_langchain_chat_openai_client()

    # 2. 基于 Pydantic 模型，创建解析器
    parser = JsonOutputParser(pydantic_object=PersonInfo)

    # 3. 创建提示模板，注入格式指令
    prompt = PromptTemplate(
        template="请根据以下文本提取信息。\n{format_instructions}\n{text}\n",
        input_variables=["text"],
        # 提供结构化的描述信息
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    # print(parser.get_format_instructions())
    # {"description": "用于存储个人信息的数据结构。", "properties": {"name": {"description": "人物姓名", "title": "Name", "type": "string"}, "age": {"description": "人物年龄", "title": "Age", "type": "integer"}, "skills": {"description": "技能列表", "items": {"type": "string"}, "title": "Skills", "type": "array"}}, "required": ["name", "age", "skills"]}

    # 4. 创建处理链 (假定 llm 已被初始化)
    chain = prompt | llm | parser

    # 5. 执行调用
    text = "张三今年30岁，他擅长Python和Go语言。"
    result = chain.invoke(input={"text": text})

    # 6. 打印结果
    print(type(result)) # <class 'dict'>
    print(result)
    # {'name': '张三', 'age': 30, 'skills': ['Python', 'Go']}

    ...


# 1. 定义期望的数据结构
class PersonInfo(BaseModel):
    """用于存储个人信息的数据结构。"""
    name: str = Field(description="人物姓名")
    age: int = Field(description="人物年龄")
    skills: List[str] = Field(description="技能列表")



def test03_output_parser_pydantic():

    llm = model_helper.get_langchain_chat_openai_client()

    # 2. 基于 Pydantic 模型，创建解析器
    parser = PydanticOutputParser(pydantic_object=PersonInfo)
    # 生成格式指令：当 PydanticOutputParser 实例化后，其 get_format_instructions() 方法会执行以下操作：
    # 调用 Pydantic 模型的 .model_json_schema() 方法，提取出该数据结构的 JSON Schema 定义。
    # 对该 Schema 进行简化，并将其嵌入到一个预设的、指导性的提示模板中。这个模板明确要求 LLM 输出一个符合该 Schema 的 JSON 对象。

    # 3. 创建提示模板，注入格式指令
    prompt = PromptTemplate(
        template="请根据以下文本提取信息。\n{format_instructions}\n{text}\n",
        input_variables=["text"],
        # 提供结构化的描述信息
        # 给 PromptTemplate 设置一个固定的模板变量 format_instructions，并将 PydanticOutputParser 生成的格式要求自动注入 Prompt 模板中。
        # format_instructions 模版指令
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    # print(parser.get_format_instructions())
    # {"description": "用于存储个人信息的数据结构。", "properties": {"name": {"description": "人物姓名", "title": "Name", "type": "string"}, "age": {"description": "人物年龄", "title": "Age", "type": "integer"}, "skills": {"description": "技能列表", "items": {"type": "string"}, "title": "Skills", "type": "array"}}, "required": ["name", "age", "skills"]}

    # 4. 创建处理链 (假定 llm 已被初始化)
    chain = prompt | llm | parser

    # 5. 执行调用
    text = "张三今年30岁，他擅长Python和Go语言。"
    result = chain.invoke(input={"text": text})

    # 6. 打印结果
    print(type(result))
    print(result)
    print(result.name)
    print(result.age)
    print(result.skills)
    # name='张三' age=30 skills=['Python', 'Go语言']

    ...


# 三、Function Calling
# Function Calling（或称 Tool Calling）是近年来 LLM 领域的一个重要进展，提升了模型与外部世界交互和生成结构化数据的能力。
# Function Calling 的本质是一个多轮对话流程，让模型、代码和外部工具（如 API）协同工作。其核心工作流如下


# 定义所有工具
def get_weather(location: str, date: str) -> str:
    return f"日期：{date} 城市：{location} 的天气很好。"

# 工具函数映射表
# 可以通过文本返回对应的该工具，之后就可以直接调用了
# 这个就是本地的工具名称与实际的工具函数映射的工具tools字典
available_functions = {
    "get_weather": get_weather,
}

# completions 和 responses 的工具 tools 定义格式不一样，所以两种情况得分开实现

def test02_openai_function_calling_completions():
    client = model_helper.get_openai_client()

    # tools 定义示例：https://developers.openai.com/zh-Hans/api/docs/guides/function-calling?api-mode=chat
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Determine weather in my location and date",
                "strict": "true",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string"
                        },
                        "date": {
                            "type": "string"
                        }
                    },
                    "additionalProperties": "false",
                    "required": [
                        "location",
                        "date"
                    ]
                }
            }
        }
    ]

    # 2、用户提问
    messages = [{"role": "user", "content": "What's the weather like in Hangzhou today on 2026-01-01?"}]
    response = client.chat.completions.create(
        model=model_helper.model_chat,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )
    res_msg = response.choices[0].message
    print(res_msg)

    # 3、判断是否要调用工具
    if res_msg.tool_calls:
        print("需要调用工具：", res_msg.tool_calls)
        #     需要调用工具： [ChatCompletionMessageFunctionToolCall(id='call_239ac4d0c37c49fca46960de', function=Function(arguments='{"location": "Hangzhou", "date": "2026-01-01"}', name='get_weather'), type='function', index=0)]
        for tool_call in res_msg.tool_calls:

            invoke_id = tool_call.id
            type = tool_call.type

            # 1. 获取函数名称
            function_name = tool_call.function.name

            # 2. 获取函数参数
            function_args = json.loads(tool_call.function.arguments)

            # 3. 根据函数名称获取 Python 函数
            function_to_call = available_functions[function_name]

            # 4. 执行函数
            function_result = function_to_call(**function_args)

            print(f"工具调用id: {invoke_id}, type: {type}, function: {function_name}, args: {function_args}, result: {function_result}")

            # 接下将工具调用返回的结果再次传给llm

            ...
    else:
        print("无须调用工具")

    ...

def test02_openai_function_calling_responses():
    client = model_helper.get_openai_client()

    # 1、定义工具
    # tools 定义示例：https://developers.openai.com/zh-Hans/api/docs/guides/function-calling?api-mode=responses
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "strict": True,
            "description": "Determine weather in my location and date",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City and country e.g. Bogotá, Colombia"
                    },
                    "date": {
                        "type": "string",
                        "description": "query date e.g. 2026-01-01, 2026-01-02"
                    },
                },
                "required": ["location", "date"],
                "additionalProperties": False,
            },
        },
    ]

    # 2、用户提问
    response = client.responses.create(
        model=model_helper.model_chat,
        input="What's the weather like in Hangzhou today on 2026-01-01?",
        tools=tools,
        tool_choice="auto",
    )

    for out in response.output:
        print(type(out))
        # <class 'openai.types.responses.response_reasoning_item.ResponseReasoningItem'>
        # <class 'openai.types.responses.response_function_tool_call.ResponseFunctionToolCall'>

        # # 3、判断是否要调用工具
        if out.type == "function_call":
            # 工具调用

            invoke_id = out.call_id
            # 1. 获取函数名称
            function_name = out.name

            # 2. 获取函数参数
            function_args = json.loads(out.arguments)

            # 3. 根据函数名称获取 Python 函数
            function_to_call = available_functions[function_name]

            # 4. 执行函数
            function_result = function_to_call(**function_args)

            print(f"工具调用id: {invoke_id}, type: {type}, function: {function_name}, args: {function_args}, result: {function_result}")

            # 接下将工具调用返回的结果再次传给llm

        else:
            # 文本消息
            print(f"消息：{out.content}")
            ...

"""
{"id":"resp_97cdf31d-71f3-9fed-85e6-2b8c53376c7c","access_programs":null,"created_at":1796190282.0,"error":null,"incomplete_details":null,"instructions":null,"metadata":{},"model":"deepseek-v4.1-flash","object":"response","output":[{"id":"rs_0d49fdef-086f-49b6-bdd1-cef9ba47711c","summary":[],"type":"reasoning","content":[{"text":"The user wants weather in Hangzhou on 2026-01-01. Note today is 2026-12-02, but they ask for 2026-01-01, which is in the past. Let me call the tool.","type":"reasoning_text"}],"encrypted_content":null,"status":"completed"},{"arguments":"{\"location\": \"Hangzhou, China\", \"date\": \"2026-01-01\"}","call_id":"call_95b7b194681549bda99783d5","name":"get_weather","type":"function_call","id":"fc_867c0144-95cc-48c4-ba99-a7938bd0d654","async_":null,"caller":null,"namespace":null,"status":"completed"}],"parallel_tool_calls":true,"temperature":1.0,"tool_choice":"auto","tools":[{"name":"get_weather","parameters":{"additionalProperties":false,"properties":{"date":{"description":"query date e.g. 2026-01-01, 2026-01-02","type":"string"},"location":{"description":"City and country e.g. Bogotá, Colombia","type":"string"}},"required":["location","date"],"type":"object"},"strict":true,"type":"function","allowed_callers":null,"async_":null,"defer_loading":null,"description":"Determine weather in my location and date","output_schema":null}],"top_p":1.0,"background":false,"completed_at":1796190283.0,"conversation":null,"image":null,"input_transformations":null,"max_output_tokens":null,"max_tool_calls":null,"moderation":null,"previous_response_id":null,"prompt":null,"prompt_cache_diagnostics":null,"prompt_cache_key":null,"prompt_cache_options":null,"prompt_cache_retention":null,"reasoning":null,"safety_identifier":null,"service_tier":"default","status":"completed","text":{"format":{"type":"text"},"verbosity":null},"tool_usage":{"image_gen":null,"web_search":null},"top_logprobs":0,"truncation":null,"usage":{"input_tokens":392,"input_tokens_details":{"cache_write_tokens":0,"cached_tokens":0,"cache_write_tokens_details":null},"output_tokens":116,"output_tokens_details":{"reasoning_tokens":51},"total_tokens":508,"x_details":[{"image_tokens":0,"input_tokens":392,"input_tokens_details":{"image_tokens":0,"text_tokens":392},"output_tokens":116,"output_tokens_details":{"reasoning_tokens":51,"text_tokens":64},"prompt_tokens_details":{"cached_tokens":0},"total_tokens":508,"x_billing_type":"response_api"}]},"user":null,"frequency_penalty":0.0,"presence_penalty":0.0,"store":true}
"""



