

from transformers import AutoModelForCausalLM, AutoTokenizer

# https://huggingface.co/docs/transformers/zh/quicktour?install=Codex&authenticate=CLI


def test_():
    # https://huggingface.co/Qwen/Qwen3-Embedding-0.6B

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Embedding-0.6B", device_map="auto")
    model_inputs = tokenizer(["The secret to baking a good cake is "], return_tensors="pt").to(model.device)
    print(model_inputs)


    ...


