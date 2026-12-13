#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 12:59
# Module    : model02_text_gennrator.py
# explain   : 文本生成

from core import model_helper

# 单纯的文本生成使用：completions
# 带有聊天功能的文本生成使用：chat.completions


def test_gen1():
    # 文本补全，做除了聊天以外的任意场景

    client = model_helper.get_openai_client()

    responses = client.completions.create(
        model=model_helper.model,
        prompt="什么是大模型应用开发",
        stream=True,
        # 返回回答的随机性
        temperature=0.7,
        # 补全时生成的最大token数量
        max_tokens=100,
        # 要生成多少个答案，默认是1，答案的多样性
        n=1,
    )

    for response in responses:
        print(response.choices[0].text, end=" ", flush=True)

    ...


def test_gen2():
    # 人机交互的场景，要求进行多次聊天
    # chat.completions 可以替换 completions
    # https://developers.openai.com/zh-Hans/api/docs/guides/conversation-state?api-mode=responses

    client = model_helper.get_openai_client()

    messages = [
            {'role':'system', 'content': '你是一个python编程高手'},
            {'role': 'user', 'content': '如何使用python实现一个快速排序'}
        ]

    response = client.chat.completions.create(
        model=model_helper.model,
        messages=messages,
        temperature=0.7,
    )

    print(response.choices[0])
    assistant_content = response.choices[0].message.content
    print(assistant_content)

    print("="*90)
    messages.append({'role': 'assistant', 'content': assistant_content})
    messages.append({'role': 'user', 'content': '在此基础上如何实现升序或降序排序，只要给一个最好的答案即可'})

    response2 = client.chat.completions.create(
        model=model_helper.model,
        messages=messages,
        temperature=0.7,
    )
    print(response2.choices[0].message.content)

    ...

from openai import OpenAI
def chat(client: OpenAI, model: str, messages: list[dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
        n=1,
    )

    return response.choices[0].message.content

def test_chat():

    client = model_helper.get_openai_client()

    messages = [
        {'role':'system', 'content': '你是一个 go 编程高手'},
        {'role': 'user', 'content': 'go 中最实用的web框架是什么？'}
    ]

    assistant_content= chat(client, model_helper.model, messages)

    print(assistant_content)
    print("="*90)

    messages.append({'role': 'assistant', 'content': assistant_content})
    messages.append({'role': 'user', 'content': '请用这个最实用的框架实现一个user的restful接口'})

    response = chat(client, model_helper.model, messages)

    print(response)

