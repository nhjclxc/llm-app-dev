#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 22:01
# Module    : model07_audio.py
# explain   :

# 语音大模型， tts 模型
# https://developers.openai.com/api/docs/guides/text-to-speech

# 给一个文本，之后返回一段录音

from pathlib import Path

from core import model_helper


def test_audio():
    speech_file_path = Path("../output/speech.mp3")

    audio_text = "如果一件事足够重要，就算胜算不在你这边，你也该去做，要学会用第一性原理去思考，跳出经验的类比，回归最基础的事实推导，坦然接纳失败，因为失败是创新里的一个选项，同时持续搭建属于自己的反馈循环，不断复盘、不断优化，普通人一样可以选择活出不凡。"


    client = model_helper.get_openai_client()
    with client.audio.speech.with_streaming_response.create(
        input=audio_text,
        model=model_helper.audio_model,
        voice="alloy", # 表示要使用怎么样的声音
        instructions="用愉快、积极的语气说话。",
    ) as response:
        #  ResponseContextManager 返回了一个文件数据
        # 保存返回的音频文件
        # 将流数据保存到指定位置
        response.stream_to_file(speech_file_path)
        ...


    ...


# 语音识别




