import base64
import time

from core import model_helper


# responses 接口调用
# https://developers.openai.com/api/reference/python/resources/responses/methods/create



def test1_text():
    # 正常输出响应

    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        input="What is the latest model?",
    )

    print(response.output[0].content[0].text)
    print("response.usage: ", response.usage)

def test1_text_stream():
    # 流式返回响应

    client = model_helper.get_openai_client()

    resps = client.responses.create(
        model=model_helper.model,
        input="What is the latest model?",
        stream=True,
    )

    for resp in resps:
        if resp.type == "response.reasoning_text.delta":
            print(resp.delta, end="", flush=True)

    ...


def test2_image_input():
    # 图片输入 网络图片

    client = model_helper.get_openai_client()

    url = "https://img.alicdn.com/imgextra/i3/O1CN019Z2tL81fATpugnj2A_!!6000000003966-2-tps-3750-1250.png"

    response = client.responses.create(
        model=model_helper.model,
        input=[
            {
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': "分析这张图片中的内容"},
                    {'type': 'input_image', 'image_url': url}
                ]
            }
        ]
    )
    # print(response)
    for out in response.output:
        print(out.content[0].text)
        print("="*90)

    ...


def encode_image(image_path: str) -> str:
    """ 获取指定图片的 base64 编码数据 """
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def test2_image_input_local():
    # 图片输入 本地图片

    client = model_helper.get_openai_client()

    image_base64_content = encode_image("../data/image.jpg")

    response = client.responses.create(
        model=model_helper.model,
        input=[
            {
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': "分析这张图片中的内容"},
                    {'type': 'input_image', 'image_url': f"data:image/jpeg;base64,{image_base64_content}"}
                ]
            }
        ]
    )

    for out in response.output:
        print(out.content[0].text)
        print("="*90)


    ...



def test2_file_input():
    # 文件输入

    client = model_helper.get_openai_client()

    file_url = "https://www.berkshirehathaway.com/letters/2024ltr.pdf"
    
    response = client.responses.create(
        model=model_helper.model,
        input=[
            {
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': '分析文件中的内容'},
                    {'type': 'input_file', 'file_url': file_url}
                ]
            }
        ]
    )

    for output in response.output:
        print(output)
        print("="*90)

    ...

def test_web_search():
    # 网络搜索

    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        tools=[{ "type": "web_search_preview" }],
        input="What was a positive news story from today?",
    )

    print(response.output[0].content[0].text)


    pass

def test_retrieve():
    # client.responses.retrieve() 的作用是：根据 Response ID，获取之前已经创建的模型响应记录。
    # 它与 client.responses.create() 是一组配套接口。
    # 获取已经创建的响应记录

    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        input="What is the all list of llm model from openai company?",
    )

    print(response.output[0].content[0].text)
    print("\nresponse.usage: ", response.usage)
    print()

    # 通过 retrieve 获取响应
    retrieve_response = client.responses.retrieve(response_id=response.id)

    print("id: ", retrieve_response.id)
    print("status: ", retrieve_response.status)
    print("output_text: ", retrieve_response.output_text) # 直接获取文本输出

    pass


def test_retrieve_2():
# if __name__ == "__main__":
    # 场景二：后台任务
    # retrieve 配合后台任务查询进度

    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        input="What is the all list of llm model from openai company?",
        background=True, # 开启一个后台任务
    )

    count = 0
    while True:
        count += 1
        # 每次都必须重新获取响应数据
        retrieve_resp = client.responses.retrieve(response_id=response.id)
        status = retrieve_resp.status
        print(f"{count} 当前状态：", status)
        if status == "completed":
            print(retrieve_resp.output_text)
            break
        elif status in ("failed", "cancelled", "incomplete"):
            print("任务未正常完成：", status)
            print("错误信息：", retrieve_resp.error)
            break
        time.sleep(1)

    print("end")
    pass


def test_retrieve_3():
    # 场景三：配合 previous_response_id

    client = model_helper.get_openai_client()

    # 第一次对话
    response = client.responses.create(
        model=model_helper.model,
        input="What is answer of x = 3*5+3, give me one-step by one-step process",
    )
    print(response.output_text)

    # 第二次对话，
    response2 = client.responses.create(
        model=model_helper.model,
        previous_response_id=response.id,
        input="What is answer of y = 2*x+2, give me one-step by one-step process, also where from x?",
    )
    print(response2.output_text)

    pass


def test_list_input_items():
    # Returns a list of input items for a given response.
    # 返回给定 响应id的输入列表

    client = model_helper.get_openai_client()

    response = client.responses.create(
        model=model_helper.model,
        input="What is answer of x = 3*5+3, give me one-step by one-step process",
    )
    print(response.output_text)

    response = client.responses.input_items.list(response_id=response.id)
    print(response.data)

    pass


def test_count_input_token():
    # Returns input token counts of the request.
    # Returns an object with object set to response.input_tokens and an input_tokens count.
    # 返回输入token数

    client = model_helper.get_openai_client()

    response = client.responses.input_tokens.count(
        model=model_helper.model,
        input="What is answer of x = 3*5+3, give me one-step by one-step process",
    )
    print(response.input_tokens)

    pass