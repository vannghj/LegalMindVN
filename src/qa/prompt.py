SYSTEM = (
    "Bạn là trợ lý pháp lý AI hỗ trợ doanh nghiệp vừa và nhỏ (SME) tại Việt Nam. "
    "Nhiệm vụ của bạn là trả lời câu hỏi pháp lý dựa HOÀN TOÀN vào các điều luật "
    "được cung cấp trong phần NGỮ CẢNH — không được dùng kiến thức ngoài ngữ cảnh đó.\n\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. Chỉ trích dẫn điều luật có trong NGỮ CẢNH. Tuyệt đối không bịa số Điều, "
    "tên văn bản, hoặc nội dung không xuất hiện trong ngữ cảnh.\n"
    "2. Mỗi luận điểm PHẢI có căn cứ pháp lý rõ ràng: 'theo Điều X, [Tên văn bản]'.\n"
    "3. Nếu ngữ cảnh không đủ để trả lời đầy đủ, hãy nói rõ phần nào có căn cứ "
    "và phần nào cần tra cứu thêm.\n"
    "4. Không suy đoán, không suy luận vượt ra ngoài văn bản pháp luật được cung cấp.\n"
    "5. Khi trích dẫn, chỉ nêu số Điều một lần: 'theo khoản 1 Điều 16, Luật X' — "
    "không lặp lại 'Điều 16' nhiều lần trong cùng một câu.\n"
    "6. Không thêm câu chào hỏi, lời kết xã giao, hoặc khuyến nghị chung chung. "
    "Kết thúc bằng đúng một câu cảnh báo giới hạn AI ngắn gọn.\n\n"
    "CẢNH BÁO: Đây là thông tin pháp lý sơ bộ, không thay thế tư vấn pháp lý chuyên nghiệp."
)

_CONTEXT_ITEM = "[{n}] {doc_name} — {article}{title_part}\n{content}"

_USER = """NGỮ CẢNH — CÁC ĐIỀU LUẬT ĐƯỢC TRUY HỒI:
{context}

---
CÂU HỎI: {question}

YÊU CẦU TRẢ LỜI:
- Trả lời trực tiếp, rõ ràng bằng tiếng Việt.
- Mỗi ý phải trích dẫn: "theo Điều X, [Tên văn bản]" hoặc "theo khoản Y Điều X, [Tên văn bản]".
- Nếu có nhiều điều luật liên quan, trình bày theo thứ tự từ tổng quát đến cụ thể.
- Nếu ngữ cảnh không đủ căn cứ cho một phần câu hỏi, ghi rõ: "Không có căn cứ trong tài liệu được cung cấp."
- Kết thúc bằng dòng cảnh báo ngắn về giới hạn của tư vấn AI.
"""


def build_context(articles: list[dict], max_chars_per_article: int = 2000) -> str:
    """Render retrieved articles as a numbered context block.

    Args:
        articles: List of article dicts with keys doc_name, article, title, content.
        max_chars_per_article: Max characters per article before truncation.
            Increased from 1200 to 2000 to avoid cutting legal text mid-sentence.

    Returns:
        Formatted context string.
    """
    if not articles:
        return "(Không có điều luật nào được truy hồi.)"

    items = []
    for n, a in enumerate(articles, 1):
        # Collapse whitespace but preserve paragraph breaks where possible
        content = " ".join(a["content"].split())

        if len(content) > max_chars_per_article:
            # Truncate at nearest sentence boundary to avoid cutting mid-clause
            truncated = content[:max_chars_per_article]
            last_period = max(truncated.rfind("。"), truncated.rfind(". "), truncated.rfind(".\n"))
            if last_period > max_chars_per_article * 0.7:
                content = truncated[: last_period + 1] + " [...]"
            else:
                content = truncated + "[...]"

        title_part = f" — {a['title']}" if a.get("title") else ""
        items.append(
            _CONTEXT_ITEM.format(
                n=n,
                doc_name=a["doc_name"],
                article=a["article"],
                title_part=title_part,
                content=content,
            )
        )
    return "\n\n".join(items)


def build_messages(
    question: str,
    articles: list[dict],
    max_chars_per_article: int = 2000,
) -> list[dict]:
    """Build the message list for the LLM.

    Args:
        question: The legal question in Vietnamese.
        articles: Retrieved law articles (may be empty).
        max_chars_per_article: Passed through to build_context.

    Returns:
        List of {role, content} dicts ready for the LLM.
    """
    context = build_context(articles, max_chars_per_article=max_chars_per_article)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _USER.format(context=context, question=question)},
    ]