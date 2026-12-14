

# streaming events
# websocket events


# - Streaming Events：通过 HTTP 流式响应（SSE），模型生成内容时，服务端不断向客户端推送事件。
# - WebSocket Events：通过 WebSocket 建立双向长连接，客户端和服务端可以持续双向发送事件。

# Streaming Events 并不是简单地把完整文本切成几段，而是把模型响应过程中的不同状态和内容变化，以事件的形式发送给客户端。

from core import model_helper


def main():
    # 测试 stream 的特性

    client = model_helper.get_openai_client()
    stream = client.responses.create(
        model=model_helper.model,
        input="简单说说python语言的特性",
        stream=True
    )

    full_text = ""
    completed = False

    first_reasoning_text = False

    for event in stream:
        # Event	作用
        # response.created	响应已创建
        # response.in_progress	响应正在执行
        # response.completed	响应成功完成
        # response.failed	响应执行失败
        # response.incomplete	响应未完整完成
        # error	流式过程中发生错误
        event_type = event.type

        # 1. Response 创建
        if event_type == "response.created":
            print("响应创建完成")

        # 2. Response 开始执行
        elif event_type == "response.in_progress":
            print("内容正在生成")

        # 3. 文本增量输出
        elif event_type == "response.output_text.delta":
            full_text += event.delta
            print(event.delta, end="", flush=True)

        # 4. 文本部分完成
        elif event_type == "response.output_text.done":
            print("\n[文本部分完成]")

        # 5. 整个 Response 成功完成
        elif event_type == "response.completed":
            completed = True
            print("\n[响应成功完成]")

        # 6. Response 执行失败
        elif event_type == "response.failed":
            print("\n[响应执行失败]", event.response)

        # 7. Response 未完整完成
        elif event_type == "response.incomplete":
            print("\n[响应未完整完成]", event.response)

        elif event_type == "response.reasoning_text.delta":
            if not first_reasoning_text:
                print("用户提问消息解析：")
                first_reasoning_text = True
            print(event.delta, end="", flush=True)

        # 8. 其他事件
        else:
            print(f"\n[其他事件] {event_type} -> {event}")

    print("\n\n最终文本：")
    print(full_text)

    pass

"""
/Users/lxc20250729/lxc/code/llm-app-dev/stage5-openai/.venv/bin/python /Users/lxc20250729/lxc/code/llm-app-dev/stage5-openai/openai03_model/model10_events.py 
响应创建完成
内容正在生成

[其他事件] response.output_item.added -> ResponseOutputItemAddedEvent(item=ResponseReasoningItem(id='rs_3434274d-1919-46d9-ae70-633460cac580', summary=[], type='reasoning', content=[], encrypted_content=None, status='in_progress'), output_index=0, sequence_number=2, type='response.output_item.added')

[其他事件] response.content_part.added -> ResponseContentPartAddedEvent(content_index=0, item_id='rs_3434274d-1919-46d9-ae70-633460cac580', output_index=0, part=PartReasoningText(text='', type='reasoning_text'), sequence_number=3, type='response.content_part.added')
用户提问消息解析：
The user asks in Chinese: "简单说说python语言的特性" - "Briefly talk about the characteristics of Python language."

I should give a concise but informative answer about Python's features. Keep it simple since they said "简单说说" (briefly).

Let me structure it well with the key characteristics:

1. 解释型语言 (Interpreted) - no compilation needed
2. 动态类型 (Dynamically typed)
3. 面向对象 + 支持多种范式 (multi-paradigm)
4. 简洁易读，indentation-based syntax
5. 丰富的标准库和第三方库 (batteries included + PyPI)
6. 跨平台
7. 自动内存管理 (garbage collection, reference counting)
8. 可扩展性 (can call C/C++, and embed)
9. 强类型但动态 (strongly typed dynamically)
10. 迭代器/生成器, 装饰器, 上下文管理器
11. GIL (Global Interpreter Lock) - a limitation
12. 胶水语言

Keep it organized and not too long. Use Chinese.

Let me write a clear answer.
[其他事件] response.reasoning_text.done -> ResponseReasoningTextDoneEvent(content_index=0, item_id='rs_3434274d-1919-46d9-ae70-633460cac580', output_index=0, sequence_number=94, text='The user asks in Chinese: "简单说说python语言的特性" - "Briefly talk about the characteristics of Python language."\n\nI should give a concise but informative answer about Python\'s features. Keep it simple since they said "简单说说" (briefly).\n\nLet me structure it well with the key characteristics:\n\n1. 解释型语言 (Interpreted) - no compilation needed\n2. 动态类型 (Dynamically typed)\n3. 面向对象 + 支持多种范式 (multi-paradigm)\n4. 简洁易读，indentation-based syntax\n5. 丰富的标准库和第三方库 (batteries included + PyPI)\n6. 跨平台\n7. 自动内存管理 (garbage collection, reference counting)\n8. 可扩展性 (can call C/C++, and embed)\n9. 强类型但动态 (strongly typed dynamically)\n10. 迭代器/生成器, 装饰器, 上下文管理器\n11. GIL (Global Interpreter Lock) - a limitation\n12. 胶水语言\n\nKeep it organized and not too long. Use Chinese.\n\nLet me write a clear answer.', type='response.reasoning_text.done')

[其他事件] response.content_part.done -> ResponseContentPartDoneEvent(content_index=0, item_id='rs_3434274d-1919-46d9-ae70-633460cac580', output_index=0, part=PartReasoningText(text='The user asks in Chinese: "简单说说python语言的特性" - "Briefly talk about the characteristics of Python language."\n\nI should give a concise but informative answer about Python\'s features. Keep it simple since they said "简单说说" (briefly).\n\nLet me structure it well with the key characteristics:\n\n1. 解释型语言 (Interpreted) - no compilation needed\n2. 动态类型 (Dynamically typed)\n3. 面向对象 + 支持多种范式 (multi-paradigm)\n4. 简洁易读，indentation-based syntax\n5. 丰富的标准库和第三方库 (batteries included + PyPI)\n6. 跨平台\n7. 自动内存管理 (garbage collection, reference counting)\n8. 可扩展性 (can call C/C++, and embed)\n9. 强类型但动态 (strongly typed dynamically)\n10. 迭代器/生成器, 装饰器, 上下文管理器\n11. GIL (Global Interpreter Lock) - a limitation\n12. 胶水语言\n\nKeep it organized and not too long. Use Chinese.\n\nLet me write a clear answer.', type='reasoning_text'), sequence_number=95, type='response.content_part.done')

[其他事件] response.output_item.done -> ResponseOutputItemDoneEvent(item=ResponseReasoningItem(id='rs_3434274d-1919-46d9-ae70-633460cac580', summary=[], type='reasoning', content=[Content(text='The user asks in Chinese: "简单说说python语言的特性" - "Briefly talk about the characteristics of Python language."\n\nI should give a concise but informative answer about Python\'s features. Keep it simple since they said "简单说说" (briefly).\n\nLet me structure it well with the key characteristics:\n\n1. 解释型语言 (Interpreted) - no compilation needed\n2. 动态类型 (Dynamically typed)\n3. 面向对象 + 支持多种范式 (multi-paradigm)\n4. 简洁易读，indentation-based syntax\n5. 丰富的标准库和第三方库 (batteries included + PyPI)\n6. 跨平台\n7. 自动内存管理 (garbage collection, reference counting)\n8. 可扩展性 (can call C/C++, and embed)\n9. 强类型但动态 (strongly typed dynamically)\n10. 迭代器/生成器, 装饰器, 上下文管理器\n11. GIL (Global Interpreter Lock) - a limitation\n12. 胶水语言\n\nKeep it organized and not too long. Use Chinese.\n\nLet me write a clear answer.', type='reasoning_text')], encrypted_content=None, status='completed'), output_index=0, sequence_number=96, type='response.output_item.done')

[其他事件] response.output_item.added -> ResponseOutputItemAddedEvent(item=ResponseOutputMessage(id='msg_9013fff8-5634-4437-b9c0-fba88d688322', content=[], role='assistant', status='in_progress', type='message', phase=None), output_index=1, sequence_number=97, type='response.output_item.added')

[其他事件] response.content_part.added -> ResponseContentPartAddedEvent(content_index=0, item_id='msg_9013fff8-5634-4437-b9c0-fba88d688322', output_index=1, part=ResponseOutputText(annotations=[], text='', type='output_text', logprobs=[]), sequence_number=98, type='response.content_part.added')
## Python 的主要特性

**1. 解释型语言**
代码不需要编译成可执行文件，由解释器逐行执行。开发调试快，但运行速度通常慢于编译型语言（如 C/C++）。

**2. 动态类型 + 强类型**
变量不用声明类型，赋值即确定；但类型检查严格，`"1" + 1` 会直接报错，不会隐式转换。

**3. 简洁、可读性高**
用缩进表示代码块，语法接近自然语言，"Life is short, I use Python" 说的就是这点。

```python
for i in range(3):
    print(i)          # 没有花括号，靠缩进
```

**4. 多范式支持**
面向对象、函数式、过程式都能写。支持装饰器、生成器、lambda、闭包等。

**5. 自带电池（Batteries Included）**
标准库非常丰富：文件处理、网络、json、正则、多线程、单元测试等开箱即用；第三方生态（PyPI）更是海量。

**6. 自动内存管理**
引用计数 + 垃圾回收，基本不用手动管理内存。

**7. 跨平台**
Windows / Linux / macOS 同一份代码基本都能跑。

**8. 可扩展、可嵌入（胶水语言）**
能通过 C 扩展调用底层代码提速，也能嵌入到 C/C++ 程序中；numpy、pytorch 等就是靠这点兼顾了性能。

**9. 常见"短板"**
- **GIL**：CPython 中同一时刻只有一个线程执行字节码，多线程不适合 CPU 密集型任务（可用多进程或 numpy 等 C 扩展绕过）。
- **运行速度**：纯 Python 循环比 C 慢，通常靠调库解决。
- **移动端/前端**支持较弱。

---

一句话总结：**语法简洁、生态强大、开发效率高，适合快速开发与胶水集成，但在极致性能和低延迟场景要谨慎。**
[文本部分完成]

[其他事件] response.content_part.done -> ResponseContentPartDoneEvent(content_index=0, item_id='msg_9013fff8-5634-4437-b9c0-fba88d688322', output_index=1, part=ResponseOutputText(annotations=[], text='## Python 的主要特性\n\n**1. 解释型语言**\n代码不需要编译成可执行文件，由解释器逐行执行。开发调试快，但运行速度通常慢于编译型语言（如 C/C++）。\n\n**2. 动态类型 + 强类型**\n变量不用声明类型，赋值即确定；但类型检查严格，`"1" + 1` 会直接报错，不会隐式转换。\n\n**3. 简洁、可读性高**\n用缩进表示代码块，语法接近自然语言，"Life is short, I use Python" 说的就是这点。\n\n```python\nfor i in range(3):\n    print(i)          # 没有花括号，靠缩进\n```\n\n**4. 多范式支持**\n面向对象、函数式、过程式都能写。支持装饰器、生成器、lambda、闭包等。\n\n**5. 自带电池（Batteries Included）**\n标准库非常丰富：文件处理、网络、json、正则、多线程、单元测试等开箱即用；第三方生态（PyPI）更是海量。\n\n**6. 自动内存管理**\n引用计数 + 垃圾回收，基本不用手动管理内存。\n\n**7. 跨平台**\nWindows / Linux / macOS 同一份代码基本都能跑。\n\n**8. 可扩展、可嵌入（胶水语言）**\n能通过 C 扩展调用底层代码提速，也能嵌入到 C/C++ 程序中；numpy、pytorch 等就是靠这点兼顾了性能。\n\n**9. 常见"短板"**\n- **GIL**：CPython 中同一时刻只有一个线程执行字节码，多线程不适合 CPU 密集型任务（可用多进程或 numpy 等 C 扩展绕过）。\n- **运行速度**：纯 Python 循环比 C 慢，通常靠调库解决。\n- **移动端/前端**支持较弱。\n\n---\n\n一句话总结：**语法简洁、生态强大、开发效率高，适合快速开发与胶水集成，但在极致性能和低延迟场景要谨慎。**', type='output_text', logprobs=[]), sequence_number=266, type='response.content_part.done')

[其他事件] response.output_item.done -> ResponseOutputItemDoneEvent(item=ResponseOutputMessage(id='msg_9013fff8-5634-4437-b9c0-fba88d688322', content=[ResponseOutputText(annotations=[], text='## Python 的主要特性\n\n**1. 解释型语言**\n代码不需要编译成可执行文件，由解释器逐行执行。开发调试快，但运行速度通常慢于编译型语言（如 C/C++）。\n\n**2. 动态类型 + 强类型**\n变量不用声明类型，赋值即确定；但类型检查严格，`"1" + 1` 会直接报错，不会隐式转换。\n\n**3. 简洁、可读性高**\n用缩进表示代码块，语法接近自然语言，"Life is short, I use Python" 说的就是这点。\n\n```python\nfor i in range(3):\n    print(i)          # 没有花括号，靠缩进\n```\n\n**4. 多范式支持**\n面向对象、函数式、过程式都能写。支持装饰器、生成器、lambda、闭包等。\n\n**5. 自带电池（Batteries Included）**\n标准库非常丰富：文件处理、网络、json、正则、多线程、单元测试等开箱即用；第三方生态（PyPI）更是海量。\n\n**6. 自动内存管理**\n引用计数 + 垃圾回收，基本不用手动管理内存。\n\n**7. 跨平台**\nWindows / Linux / macOS 同一份代码基本都能跑。\n\n**8. 可扩展、可嵌入（胶水语言）**\n能通过 C 扩展调用底层代码提速，也能嵌入到 C/C++ 程序中；numpy、pytorch 等就是靠这点兼顾了性能。\n\n**9. 常见"短板"**\n- **GIL**：CPython 中同一时刻只有一个线程执行字节码，多线程不适合 CPU 密集型任务（可用多进程或 numpy 等 C 扩展绕过）。\n- **运行速度**：纯 Python 循环比 C 慢，通常靠调库解决。\n- **移动端/前端**支持较弱。\n\n---\n\n一句话总结：**语法简洁、生态强大、开发效率高，适合快速开发与胶水集成，但在极致性能和低延迟场景要谨慎。**', type='output_text', logprobs=[])], role='assistant', status='completed', type='message', phase=None), output_index=1, sequence_number=267, type='response.output_item.done')

[响应成功完成]


最终文本：
## Python 的主要特性

**1. 解释型语言**
代码不需要编译成可执行文件，由解释器逐行执行。开发调试快，但运行速度通常慢于编译型语言（如 C/C++）。

**2. 动态类型 + 强类型**
变量不用声明类型，赋值即确定；但类型检查严格，`"1" + 1` 会直接报错，不会隐式转换。

**3. 简洁、可读性高**
用缩进表示代码块，语法接近自然语言，"Life is short, I use Python" 说的就是这点。

```python
for i in range(3):
    print(i)          # 没有花括号，靠缩进
```

**4. 多范式支持**
面向对象、函数式、过程式都能写。支持装饰器、生成器、lambda、闭包等。

**5. 自带电池（Batteries Included）**
标准库非常丰富：文件处理、网络、json、正则、多线程、单元测试等开箱即用；第三方生态（PyPI）更是海量。

**6. 自动内存管理**
引用计数 + 垃圾回收，基本不用手动管理内存。

**7. 跨平台**
Windows / Linux / macOS 同一份代码基本都能跑。

**8. 可扩展、可嵌入（胶水语言）**
能通过 C 扩展调用底层代码提速，也能嵌入到 C/C++ 程序中；numpy、pytorch 等就是靠这点兼顾了性能。

**9. 常见"短板"**
- **GIL**：CPython 中同一时刻只有一个线程执行字节码，多线程不适合 CPU 密集型任务（可用多进程或 numpy 等 C 扩展绕过）。
- **运行速度**：纯 Python 循环比 C 慢，通常靠调库解决。
- **移动端/前端**支持较弱。

---

一句话总结：**语法简洁、生态强大、开发效率高，适合快速开发与胶水集成，但在极致性能和低延迟场景要谨慎。**

进程已结束，退出代码为 0



"""

if __name__ == "__main__":
    main()
