#!/usr/bin/python
# -*- coding: utf-8 -*-
# Author    : LuoXianchao
# Datetime  : 2026/12/14 21:39
# Module    : main.py
# explain   : 项目入口

# 书籍翻译项目，要求支持 pdf、word 翻译

import argparse
import os
from pathlib import Path

import dotenv

from openai05_book_translate.config import config
from openai05_book_translate.parser.parser import Parser
from openai05_book_translate.entry.entry import Book, Page, Content, ContentType
from openai05_book_translate.ai_model.ai_model import AiModelType, AIModel


def do_translate(input, output, output_file_format, base_url, api_key, model):
    # 1、解析原始文件
    # 2、构造 book， 通过 metadata.page_number 确定 页码
    # 3、调用模型进行批量翻译，并设置翻译结果
    # 4、将翻译结果输出

    # 1、解析原始文件
    parser = Parser(Path(input))
    parser.parse() # 解析
    docs = parser.get_result() # 获取文档解析结果
    print("文档长度：", len(docs))

    # 构造 page_map 的list对象
    page_map = {}
    for doc in docs:
        page_number = doc["metadata"].get("page_number")
        if page_number and page_number in page_map:
            page_map[page_number].append(doc)
        else:
            page_map[page_number] = [doc]

    # 构造 book
    book: Book = Book(input)
    for pages in page_map.values():
        page_item: Page = Page()
        for doc in pages:
            doc_type = doc.get('type')
            content_type = ContentType.TEXT
            if doc_type and doc_type == 'Table':
                content_type = ContentType.TABLE
            text = doc.get('text')
            page_item.add_content(Content(content_type, text))
        book.add_page(page_item)
    print("文档构造页数：", len(book.pages))


    print("开始翻译")
    page_count: int = 0
    aimodel = AIModel(AiModelType.OpenAI, base_url, api_key, model)
    for page in book.get_pages():
        print(f"翻译 Page 中... {page_count}/{len(book.pages)} ")
        content_count: int = 0
        for content in page.contents:
            print(f"翻译 Content 中... {content_count}/{len(page.contents)} ")
            src_content = content.original_content
            translate_content, flag = aimodel.translate(src_content)
            content.set_translation_content(translate_content, flag)
            print("Src: ", src_content)
            print("Translate: ", translate_content)
            print(f"翻译 Content 完成... {content_count}/{len(page.contents)} ")
            print("-"*50)
            content_count += 1
        print(f"翻译 Page 完成 {page_count}/{len(book.pages)} ")
        print("="*100)
        page_count += 1



def parse_arguments():
    """ 解析命令行参数 """

    parser = argparse.ArgumentParser()
    # 定义参数
    parser.add_argument("--input", type=str, help="要翻译的原始文件路径")
    parser.add_argument("--output", type=str, help="翻译后输出的文件路径")
    parser.add_argument("--output-file-format", type=str, default='txt', help="翻译后输出的文件路径", choices=['txt', 'pdf', 'md'])
    parser.add_argument("--base_url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="大模型供应商地址")
    parser.add_argument("--api_key", type=str, help="大模型密钥")
    parser.add_argument("--model", type=str, default="deepseek-v4.1-flash-1017", help="要使用的大模型名称")
    parser.add_argument("--config", type=str, default="./openai05_book_translate/config/config.yaml", help="配置文件地址")

    # 解析参数
    return parser.parse_args()

def load_env():
    dotenv.load_dotenv(print(Path(__file__).parent.with_name(".env")))
    base_url = os.getenv("BASE_URL")
    api_key = os.environ.get("API_KEY")
    model = os.environ.get("MODEL")
    # print(base_url)
    # print(api_key)
    # print(model)
    return base_url, api_key, model



def main():
    base_url, api_key, model = load_env()
    print("默认的大模型配置：", base_url, api_key, model )

    args = parse_arguments()
    print("读取到的参数：", args)

    if args.base_url:
        base_url = args.base_url
    if args.api_key:
        api_key = args.api_key
    if args.model:
        model = args.model
    # # 参数优先使用命令行的，如果命令行没有该参数，那么回退到使用配置文件的
    # config_loader = config.ConfigLoader(args.config)
    # cfg = config_loader.load_config()
    # print(cfg)
    # print(cfg['common'])

    do_translate(args.input, args.output, args.output_file_format, base_url, api_key, model)

    pass


if __name__ == '__main__':
    print("开始运行程序")
    main()


# uv run python -m openai05_book_translate.main --input=/Users/lxc20250729/lxc/code/llm-app-dev/stage5-openai/data/paper.pdf --output=./output --output-file-format=pdf
