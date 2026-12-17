

from transformers import pipeline


def test1():
    # https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731?library=transformers

    pipe = pipeline("text-generation", model="deepseek-ai/DeepSeek-V4-Flash-0731")
    messages = [
        {"role": "user", "content": "Who are you?"},
    ]
    print(pipe(messages))

