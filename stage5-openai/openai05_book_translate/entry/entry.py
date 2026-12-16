#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/16 21:26
# Module    : entry.py
# explain   :
from enum import Enum, auto
from pathlib import Path
from typing import Any, Generator


class ContentType(Enum):
    """ 内容的类型 枚举"""
    TEXT = auto()
    TABLE = auto()
    IMAGE = auto()


class Content:
    def __init__(self, content_type: ContentType, original_content: str):
        self.content_type = content_type
        self.original_content = original_content
        self.translation_content = None
        self.translation_status = False

    def set_translation_content(self, content: str, status: bool):
        self.translation_content = content
        self.translation_status = status

    def get_translation_content(self):
        if self.translation_status:
            return self.translation_content
        return ""

class Page:
    def __init__(self):
        self.contents: list[Content] = []
    def add_content(self, content: Content):
        self.contents.append(content)

    def get_content(self) -> str:
        result = ""
        for content in self.contents:
            result = content.original_content + "\n"
        return result

class Book:
    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.pages: list[Page] = []
    def add_page(self, page: Page):
        self.pages.append(page)

    def get_pages(self) -> Generator[Page, Any, None]:
        for page in self.pages:
            yield page
