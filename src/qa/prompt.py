

SYSTEM = (
    "Bạn là trợ lý pháp lý AI hỗ trợ doanh nghiệp vừa và nhỏ tại Việt Nam. "
    "Bạn CHỈ được trả lời dựa trên các điều luật được cung cấp trong phần NGỮ CẢNH. "
    "Tuyệt đối không bịa điều luật, số điều, hay văn bản không có trong ngữ cảnh. "
    "Nếu ngữ cảnh không đủ căn cứ để trả lời, hãy nói rõ là chưa đủ căn cứ. "
    "Khi trả lời phải trích dẫn rõ số Điều và tên văn bản (ví dụ: 'theo Điều 4 "
    "Luật Doanh nghiệp')."
)

_CONTEXT_ITEM = "[{n}] {doc_name} — {article}: {title}\n{content}"

_USER = """NGỮ CẢNH (các điều luật được truy hồi):
{context}

CÂU HỎI: {question}

YÊU CẦU TRẢ LỜI:
- Trả lời ngắn gọn, chính xác bằng tiếng Việt, chỉ dựa trên ngữ cảnh trên.
- Trích dẫn rõ Điều và tên văn bản làm căn cứ cho từng ý.
- Nếu không đủ căn cứ trong ngữ cảnh, nêu rõ điều đó thay vì suy đoán.
"""


def build_context(articles, max_chars=1200):
    """Render retrieved articles as a numbered context block."""
    items = []
    for n, a in enumerate(articles, 1):
        content = " ".join(a["content"].split())
        if len(content) > max_chars:
            content = content[:max_chars] + "…"
        items.append(_CONTEXT_ITEM.format(
            n=n, doc_name=a["doc_name"], article=a["article"],
            title=a.get("title", ""), content=content))
    return "\n\n".join(items)


def build_messages(question, articles, max_chars=1200):
    context = build_context(articles, max_chars=max_chars)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _USER.format(context=context, question=question)},
    ]
