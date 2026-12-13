#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/13 12:38
# Module    : model01_intro.py
# explain   :


from core import model_helper

def test_list_model():
    # 查询当前大模型供应商支持的所有可用模型列表
    # chatgpt官方支持的列表：https://developers.openai.com/zh-Hans/api/docs/models/all

    client = model_helper.get_openai_client()

    models = client.models.list()

    for model in models.data:
        print(model) # model.id

    # qwen-deep-research
    ...


def test_model_retrieve():
    # 根据模型名称获取模型信息
    model_name = "qwen-deep-research"

    client = model_helper.get_openai_client()
    model_info = client.models.retrieve(model_name) # 取回
    print(model_info)
    # Model(id='qwen-deep-research', created=1795071819, object='model', owned_by='system', shutdown_date=None, extra_info={'default_envs': {'num_beams': 1, 'seed': 1234, 'max_tokens': 131072, 'presence_penalty': 0.0, 'no_repeat_ngram_size': 0, 'early_stopping': 1, 'do_sample': 1, 'n': 1, 'top_p': 0.8, 'best_of': 1, 'top_k': 0, 'stop_words_list': [[151643], [151644], [151645], [47671, 144575], [144575, 14098, 144575]], 'temperature': 1.0, 'max_input_tokens': 129024, 'repetition_penalty': 1.0, 'length_penalty': 0.0, 'max_output_tokens': 8192}})
    ...

