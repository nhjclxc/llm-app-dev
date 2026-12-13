#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 16:18
# Module    : model05_assistant.py
# explain   :

from core import model_helper

def test_assistant_1():

    # 定义客户端
    client = model_helper.get_openai_client()

    # 1、创建一个助手
    assistant = client.beta.assistants.create(
        name="我是一个编程助手",
        instructions="你是一个 Python 编程高手，接下来将回答我有关 Python 编程方面的知识。",
        # Tools can be of types `code_interpreter`, `file_search`, or `function`
        # 与步骤有关的都是选择 code_interpreter
        tools=[{'type': 'code_interpreter'}],
        model=model_helper.model
    )

    # 2、创建一个线程，可以理解为是一次会话 session ，里面回保存聊天记录
    thread = client.beta.threads.create() # The Assistants API is deprecated in favor of the Responses API

    # 3、往线程里面发消息
    message = client.beta.threads.messages.create(
        thread_id=thread.id, # 告诉他这个消息往哪个线程发送
        role="user",
        content="python如何实现快速排序"
    )

    # 4、处理响应
    # 4.1、处理完成之后，再一次性拿结果

    # 向线程中拉回处理完成的消息
    run = client.beta.threads.runs.create_and_poll(
        thread_id=thread.id,
        assistant_id=assistant.id,
        instructions="你是一个python高手，名字叫做万能助手，我是你的老板"
    )
    print("消息状态：", run.status)
    if run.status == "completed":
        # 向线程中拉回处理完成的消息
        messages = client.beta.threads.messages.list(thread_id=thread.id,)
        for message in messages:
            print(f"{message.role}： {message.content}")


    # 关闭和删除线程， 和助手
    client.beta.threads.delete(thread_id=thread.id)
    client.beta.assistants.delete(assistant_id=assistant.id)
    ...


def test_assistant_2():
    # 定义客户端
    client = model_helper.get_openai_client()

    # 1、创建一个助手
    assistant = client.beta.assistants.create(
        name="我是一个编程助手",
        instructions="你是一个 Python 编程高手，接下来将回答我有关 Python 编程方面的知识。",
        # Tools can be of types `code_interpreter`, `file_search`, or `function`
        # 与步骤有关的都是选择 code_interpreter
        tools=[{'type': 'code_interpreter'}],
        model=model_helper.model
    )

    # 2、创建一个线程，可以理解为是一次会话 session ，里面回保存聊天记录
    thread = client.beta.threads.create()  # The Assistants API is deprecated in favor of the Responses API

    # 3、往线程里面发消息
    message = client.beta.threads.messages.create(
        thread_id=thread.id,  # 告诉他这个消息往哪个线程发送
        role="user",
        content="python如何实现快速排序"
    )

    # 4、处理响应

    # 向线程中拉回处理完成的消息
    stream = client.beta.threads.runs.create(
        thread_id=thread.id,
        assistant_id=assistant.id,
        instructions="你是一个python高手，名字叫做万能助手，我是你的老板",
        stream=True
    )
    # 4.2、边处理边回答，即流式返回

    # 遍历流中的事件
    for event in stream:
        # 返回的每一个token都是一个json对象
        print(event.model_dump_json(indent=2, exclude_unset=True))

    # 关闭和删除线程， 和助手
    client.beta.threads.delete(thread_id=thread.id)
    client.beta.assistants.delete(assistant_id=assistant.id)
    ...


def test_assistant_3():
    # 使用 assistant 进行交互式聊天


    client = model_helper.get_openai_client()

    # 创建助手
    assistant = client.beta.assistants.create(
        name="你是一个编程助手",
        instructions="你是一个python编程高手",
        tools=[{'type': 'code_interpreter'}],
        model=model_helper.model,
    )

    # 创建会话
    thread = client.beta.threads.create()

    # 往线程里面添加消息
    messages = client.beta.threads.messages.create(
        thread_id=thread.id,
        role="user",
        content="如何使用python实现一个快速排序"
    )

    # 拉取消息
    stream = client.beta.threads.runs.create(
        thread_id=thread.id,
        assistant_id=assistant.id,
        stream=True,
    )
    # 遍历输出消息
    for event in stream:
        print(event.model_dump_json(indent=2, exclude_unset=True))


    # 继续问
    messages2 = client.beta.threads.messages.create(
        thread_id=thread.id,
        role="user",
        content="在此基础上实现支持升序和降序的参数调用函数"
    )

    # 拉取消息
    stream = client.beta.threads.runs.create(
        thread_id=thread.id,
        assistant_id=assistant.id,
        stream=True,
    )
    for event in stream:
        print(event.model_dump_json(indent=2, exclude_unset=True))

    # 关闭资源
    client.beta.threads.delete(thread_id=thread.id)
    client.beta.assistants.delete(assistant_id=assistant.id)



    ...