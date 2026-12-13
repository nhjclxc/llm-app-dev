#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 17:33
# Module    : model06_image.py
# explain   :
import base64
import io

from core import model_helper
# llm 实现图片解析

# 注意以下使用模型的时候要使用多模态的模型

def test_online_image():
    # 处理在线图片

    client = model_helper.get_openai_client()

    img_url = "https://i.pinimg.com/736x/c4/01/ca/c401ca71513a3dddeda02fbaaa3bdb77.jpg"
    img_url = "https://img.alicdn.com/imgextra/i3/O1CN019Z2tL81fATpugnj2A_!!6000000003966-2-tps-3750-1250.png"

    """
    字段	作用
    type: image_url	声明当前内容是图片
    image_url.url	图片 URL，可以是 HTTP URL，也可以是 Base64 Data URL
    """
    stream = client.chat.completions.create(
        model=model_helper.model,
        # model=model_helper.mt_model,
        messages=[
            {'role': 'system', 'content': '你是一个图片内容解析大师'},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': "请分析这张网络图片里面的内容，使用中文回答"},
                {'type': 'image_url', 'image_url': {
                    'url': img_url
                }},
            ]},
        ],
        stream=True,
    )

    for chunk in stream:
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)

    ...


from pathlib import Path

def encode_image(img_path: str):
    """ 实现图片base64编码 """
    with open(Path(img_path), "rb") as f:
        base64_content = base64.b64encode(f.read()).decode("utf-8")
        # print(base64_content)
        return base64_content

def test_online_local():
    # 处理本地图片

    # 本地图片必须先转化为base64编码的格式数据
    # base64_content = encode_image("../data/image.jpg")
    base64_content = encode_image("../data/mmexport1797170309786.jpg")

    client = model_helper.get_openai_client()

    stream = client.chat.completions.create(
        model=model_helper.model,
        # model=model_helper.mt_model,
        messages=[
            {'role': 'system', 'content': '你是一个图片内容解析大师'},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': "请分析这张本地图片里面的内容，使用中文回答"},
                {'type': 'image_url', 'image_url': {
                    'url': f"data:image/jpeg;base64,{base64_content}"
                }},
            ]},
        ],
        stream=True,
    )

    for chunk in stream:
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)


    ...