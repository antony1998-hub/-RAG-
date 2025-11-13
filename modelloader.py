import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def load_llm(model_name: str, quantization: str = "8bit", trust_remote_code: bool = True):
    """
    加载大语言模型，支持 8-bit / 4-bit 量化
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 量化配置
    quant_config = None
    dtype = torch.float16

    if quantization == "8bit":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        dtype = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True
    )

    print(f"模型 {model_name} 加载成功（{quantization} 量化）")
    return model, tokenizer