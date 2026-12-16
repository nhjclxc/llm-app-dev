#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/14 21:52
# Module    : config.py
# explain   :

import yaml

class ConfigLoader(object):
    """ Yaml 配置文件加载器 """

    def __init__(self, config_file: str):
        self.config_file = config_file

    def load_config(self):
        with open(self.config_file, 'r', encoding='utf-8') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config
