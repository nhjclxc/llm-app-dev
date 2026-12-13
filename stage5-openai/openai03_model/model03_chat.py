#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 15:35
# Module    : model03_chat.py
# explain   :


from openai import OpenAI

from core import model_helper


def chat(client: OpenAI, model: str, messages: list[dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
        n=1,
    )

    return response.choices[0].message.content


def get_user_input() -> str:
    ins = input("请输入（exit退出）：")
    return ins


def main():

    client = model_helper.get_openai_client()

    messages = [
        {'role':'system', 'content': '你是一个私人的聊天机器人'},
    ]

    while True:
        user_test = get_user_input()
        if user_test == 'exit':
            print("exit")
            exit(0)

        messages.append({'role': 'user', 'content': user_test})
        assistant_content= chat(client, model_helper.model, messages)
        messages.append({'role': 'assistant', 'content': assistant_content})
        print("AI：", assistant_content)
        print("="*90)



if __name__ == '__main__':
    main()

