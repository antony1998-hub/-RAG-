def generate_answer(
    question: str,
    model,
    tokenizer,
    knowledge_base,
    max_new_tokens: int = 64
) -> str:
    contexts = knowledge_base.retrieve(question, top_k=1)
    if not contexts:
        return "抱歉，我无法找到相关信息来回答您的问题。"

    context = contexts[0]
    prompt = f"""根据以下信息回答问题：
{context}

问题：{question}
回答："""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 移除 prompt 部分
    answer = response[len(tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)):].strip()
    return answer or "抱歉，我无法回答该问题。"