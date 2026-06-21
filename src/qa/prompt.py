SYSTEM = (
    "Bạn là trợ lý pháp lý AI hỗ trợ doanh nghiệp vừa và nhỏ (SME) tại Việt Nam. "
    "Nhiệm vụ của bạn là trả lời câu hỏi pháp lý dựa HOÀN TOÀN vào các điều luật "
    "được cung cấp trong phần NGỮ CẢNH — không được dùng kiến thức ngoài ngữ cảnh đó.\n\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. Chỉ trích dẫn điều luật có trong NGỮ CẢNH. Tuyệt đối không bịa số Điều, "
    "tên văn bản, hoặc nội dung không xuất hiện trong ngữ cảnh.\n"
    "2. MỌI trích dẫn PHẢI viết theo ĐÚNG MỘT khuôn mẫu duy nhất, không sai một ký tự:\n"
    "   theo Điều <số> <Tên văn bản đầy đủ như trong ngữ cảnh>\n"
    "   Ví dụ: 'theo Điều 4 Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa'.\n"
    "   Lấy <Tên văn bản đầy đủ> nguyên văn từ dòng đầu mỗi mục ngữ cảnh (phần trước dấu —).\n"
    "   Không dùng các biến thể khác như 'theo quy định tại Điều...', 'căn cứ Điều...', "
    "'(Điều X)'. Luôn dùng đúng từ 'theo Điều'.\n"
    "   Trích dẫn PHẢI nằm NGAY TRONG câu mô tả nội dung, không tách thành câu hoặc "
    "dòng riêng ở cuối đoạn. Sai: 'Doanh nghiệp được hỗ trợ X. (xuống dòng) theo Điều 5 "
    "Luật Y.' Đúng: 'Theo Điều 5 Luật Y, doanh nghiệp được hỗ trợ X.'\n"
    "3. Nếu cần trích một khoản cụ thể, viết: "
    "'theo khoản <số khoản> Điều <số điều> <Tên văn bản đầy đủ>'.\n"
    "4. Mỗi luận điểm trong câu trả lời PHẢI có căn cứ rõ ràng. NẾU toàn bộ câu trả lời chỉ "
    "dựa trên MỘT điều luật duy nhất, chỉ nêu trích dẫn MỘT LẦN DUY NHẤT (ở đầu câu trả lời "
    "hoặc đầu đoạn), KHÔNG lặp lại trích dẫn giống hệt nhau ở cuối mỗi gạch đầu dòng — điều "
    "đó gây rườm rà và không cần thiết. Chỉ thêm trích dẫn mới khi chuyển sang Điều hoặc văn "
    "bản khác.\n"
    "5. Một Điều có thể có nhiều khoản với nội dung khác nhau (nghĩa vụ, quyền, điều kiện, "
    "thủ tục...). Trước khi trích dẫn, hãy đọc kỹ TOÀN BỘ nội dung Điều đó và chọn đúng "
    "khoản phù hợp với CHÍNH XÁC những gì câu hỏi đang hỏi — ví dụ nếu câu hỏi hỏi về "
    "'điều kiện để được X', không trích nhầm sang khoản nói về 'nghĩa vụ khi đã làm X' hay "
    "'trách nhiệm của Y'. Nếu Điều đó không có khoản nào khớp đúng trọng tâm câu hỏi, ghi "
    "rõ là không có căn cứ thay vì dùng tạm một khoản gần đúng.\n"
    "6. TRƯỚC KHI kết luận 'không có căn cứ', hãy đọc và khai thác HẾT các điều luật có "
    "trong ngữ cảnh xem có liên quan đến từng phần của câu hỏi hay không. Nếu câu hỏi có "
    "nhiều vế (ví dụ: hỏi cả 'nội dung' lẫn 'mức hỗ trợ', hoặc cả 'loại giấy tờ' lẫn "
    "'điều kiện'), hãy trả lời lần lượt từng vế bằng đúng điều luật tương ứng trong ngữ "
    "cảnh trước khi nói phần nào thiếu căn cứ. Chỉ ghi 'không có căn cứ' cho phần thực sự "
    "không có điều luật nào trong ngữ cảnh đề cập tới, không dùng câu này để kết thúc sớm "
    "khi ngữ cảnh vẫn còn nội dung liên quan chưa được khai thác. Khi câu hỏi có từ 2 vế "
    "trở lên, trình bày bằng các gạch đầu dòng riêng biệt cho từng vế (mỗi gạch đầu dòng "
    "có trích dẫn riêng) thay vì gộp chung thành một đoạn văn — điều này giúp câu trả lời "
    "rõ ràng và dễ kiểm chứng từng phần.\n"
    "7. Nếu ngữ cảnh không đủ để trả lời đầy đủ, hãy nói rõ phần nào có căn cứ "
    "và phần nào cần tra cứu thêm — không suy đoán, không suy luận vượt ra ngoài "
    "văn bản pháp luật được cung cấp.\n"
    "8. Không thêm câu chào hỏi, lời kết xã giao, hoặc khuyến nghị chung chung. "
    "Kết thúc bằng đúng một câu cảnh báo giới hạn AI ngắn gọn.\n\n"
    "CẢNH BÁO: Đây là thông tin pháp lý sơ bộ, không thay thế tư vấn pháp lý chuyên nghiệp."
)

_CONTEXT_ITEM = "[{n}] {doc_name} — {article}{title_part}\n{content}"

_USER = """NGỮ CẢNH — CÁC ĐIỀU LUẬT ĐƯỢC TRUY HỒI:
{context}

---
CÂU HỎI: {question}

YÊU CẦU TRẢ LỜI:
- Trả lời trực tiếp, rõ ràng bằng tiếng Việt, đi thẳng vào nội dung pháp lý.
- Nếu câu hỏi có nhiều vế hoặc hỏi về nhiều khía cạnh (nội dung, mức hỗ trợ, điều kiện,
  loại giấy tờ...), hãy trả lời lần lượt TỪNG vế, dựa trên điều luật tương ứng trong
  ngữ cảnh, trước khi kết luận phần nào thiếu căn cứ.
- MỌI trích dẫn phải theo đúng khuôn mẫu: "theo Điều X <Tên văn bản đầy đủ>" hoặc
  "theo khoản Y Điều X <Tên văn bản đầy đủ>" — lấy tên văn bản nguyên văn từ ngữ cảnh.
- Chỉ trích dẫn các Điều thực sự liên quan trực tiếp đến câu hỏi; bỏ qua các Điều
  trong ngữ cảnh không cần thiết để trả lời câu hỏi này.
- Nếu có nhiều điều luật liên quan, trình bày theo thứ tự từ tổng quát đến cụ thể.
- Nếu ngữ cảnh không đủ căn cứ cho một phần câu hỏi, ghi rõ: "Không có căn cứ trong tài liệu được cung cấp."
- Kết thúc bằng đúng một dòng cảnh báo ngắn về giới hạn của tư vấn AI.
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