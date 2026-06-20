
import os
import re
import glob
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IN_DIR = os.path.join(BASE_DIR, "data", "interim")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")

# --- regexes -----------------------------------------------------------------
RE_ARTICLE = re.compile(r"^Điều\s+(\d+)\s*\.?\s*(.*)$")          # Điều 4. <title>
RE_CLAUSE = re.compile(r"^(\d+)\s*\.\s+(.*)$")                    # 10. <text>
RE_SECTION = re.compile(r"^(Chương|Mục|Phần|PHẦN)\b")            # headings to skip
RE_ENACT = re.compile(r"ban hành\s+(.+?)\s*[.;]")               # "...ban hành Luật X."
# closing formula that follows the last article (stop collecting content here)
RE_CLOSING = re.compile(r"^Luật\s+này\s+quy định", re.I)


def normalize(raw):
    """Split Word text into clean, non-empty paragraphs."""
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "\n", raw)
    return [p.strip() for p in raw.split("\n") if p.strip()]


def doc_id_from_name(base):
    """'59_2020_QH14_427301' -> '59/2020/QH14'."""
    parts = base.split("_")
    return "/".join(parts[:3])


# Document types, longest-first so "Bộ luật" matches before "Luật".
DOC_TYPES = ["Bộ luật", "Luật", "Pháp lệnh", "Nghị quyết", "Nghị định",
             "Thông tư", "Hiến pháp"]


def doc_type_of(title):
    """The 'Loại văn bản' derived from the official title's leading word(s)."""
    low = title.lower()
    for t in DOC_TYPES:
        if low.startswith(t.lower()):
            return t
    return "Luật"


def extract_doc_name(paras, doc_id):
    """Build '<Loại> <id> <Trích yếu>' (e.g. 'Luật 59/2020/QH14 Luật Doanh nghiệp',
    'Bộ luật 91/2015/QH13 Bộ luật Dân sự') from the 'Quốc hội ban hành ...' line."""
    title = None
    for p in paras[:40]:
        m = RE_ENACT.search(p)
        if m:
            title = m.group(1).strip()
            break
    if not title:
        # fallback: the all-caps heading right after the 'LUẬT' / 'BỘ LUẬT' line
        for i, p in enumerate(paras[:30]):
            if p.upper() in ("LUẬT", "BỘ LUẬT", "PHÁP LỆNH", "NGHỊ QUYẾT"):
                kind = p.title()
                if i + 1 < len(paras):
                    title = f"{kind} {paras[i + 1].capitalize()}"
                break
    if not title:
        return f"Luật {doc_id}"
    return f"{doc_type_of(title)} {doc_id} {title}".strip()


def parse_document(path):
    """Parse a law text into a structured list of articles.

    Returns (base, doc_id, doc_name, articles), where each article is:
      {"num": int, "label": "Điều 4", "title": "Giải thích từ ngữ",
       "lead": [chapeau paragraphs], "clauses": [{"num": int, "text": str}]}
    """
    base = os.path.splitext(os.path.basename(path))[0]
    paras = normalize(open(path, "r", encoding="utf-8").read())
    doc_id = doc_id_from_name(base)
    doc_name = extract_doc_name(paras, doc_id)

    articles = []
    cur = None              # current article dict
    clause_buf = None       # list of paras for the current clause (None = none open)
    skip_title = False      # skip the all-caps title line after a section heading
    stopped = False

    def close_clause():
        nonlocal clause_buf
        if clause_buf is not None:
            num, first = clause_buf[0]
            text = "\n".join([first] + clause_buf[1:]).strip()
            cur["clauses"].append({"num": num, "text": text})
        clause_buf = None

    for p in paras:
        if stopped:
            break
        p = p.strip()
        m_art = RE_ARTICLE.match(p)
        if m_art:
            if cur is not None:
                close_clause()
                articles.append(cur)
            num = int(m_art.group(1))
            cur = {"num": num, "label": f"Điều {num}",
                   "title": m_art.group(2).strip(), "lead": [], "clauses": []}
            clause_buf = None
            skip_title = False
            continue

        if cur is None:
            continue  # document header / preamble

        if RE_CLOSING.match(p):
            # chỉ stop nếu sau đó KHÔNG còn "Điều"
            if "Điều" not in "\n".join(paras[paras.index(p):paras.index(p) + 20]):
                stopped = True
                break

        if RE_SECTION.match(p):
            close_clause()
            skip_title = True   # next line is the section's all-caps title
            continue
        if skip_title:
            skip_title = False
            continue

        m_cl = RE_CLAUSE.match(p)
        if m_cl:
            close_clause()
            clause_buf = [(int(m_cl.group(1)), m_cl.group(2).strip())]
        elif clause_buf is not None:
            clause_buf.append(p)        # continuation / point (a) b)... of clause
        else:
            cur["lead"].append(p)       # chapeau before the first clause

    if cur is not None:
        close_clause()
        articles.append(cur)
    return base, doc_id, doc_name, articles


def to_clause_chunks(doc_id, doc_name, articles):
    out = []
    for a in articles:
        # Remove "Điều N." prefix — keep only the title
        head = a['title'].strip().rstrip(".")
        lead_content = "\n".join([head] + a["lead"]).strip()
        if lead_content:
            out.append({
                "chunk_id": f"{doc_id}_D{a['num']}",
                "doc_id": doc_id, "doc_name": doc_name,
                "article": a["label"], "clause": None, "content": lead_content,
            })
        for c in a["clauses"]:
            out.append({
                "chunk_id": f"{doc_id}_D{a['num']}_K{c['num']}",
                "doc_id": doc_id, "doc_name": doc_name,
                "article": a["label"], "clause": f"Khoản {c['num']}",
                "content": c["text"],
            })
    return out


def to_article_docs(doc_id, doc_name, articles):
    out = []
    for a in articles:
        # Same here — start with title only, no "Điều N." prefix
        lines = [a['title'].strip().rstrip(".")]
        lines += a["lead"]
        lines += [f"{c['num']}. {c['text']}" for c in a["clauses"]]
        out.append({
            "article_id": f"{doc_id}_D{a['num']}",
            "doc_id": doc_id, "doc_name": doc_name,
            "article": a["label"], "title": a["title"],
            "n_clauses": len(a["clauses"]),
            "content": "\n".join(lines).strip(),
        })
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    chunks_all = open(os.path.join(OUT_DIR, "all_chunks.jsonl"), "w", encoding="utf-8")
    arts_all = open(os.path.join(OUT_DIR, "articles.jsonl"), "w", encoding="utf-8")
    n_chunks = n_arts = 0
    files = sorted(glob.glob(os.path.join(IN_DIR, "*.txt")))
    for path in files:
        base, doc_id, doc_name, articles = parse_document(path)
        chunks = to_clause_chunks(doc_id, doc_name, articles)
        arts = to_article_docs(doc_id, doc_name, articles)

        with open(os.path.join(OUT_DIR, base + ".jsonl"), "w", encoding="utf-8") as f:
            for c in chunks:
                line = json.dumps(c, ensure_ascii=False)
                f.write(line + "\n")
                chunks_all.write(line + "\n")
        for a in arts:
            arts_all.write(json.dumps(a, ensure_ascii=False) + "\n")

        n_chunks += len(chunks)
        n_arts += len(arts)
        print(f"{base:28s} {len(arts):4d} điều / {len(chunks):4d} chunks  | {doc_name}")
    chunks_all.close()
    arts_all.close()
    print(f"\nTotal: {n_arts} articles, {n_chunks} clause-chunks from "
          f"{len(files)} documents -> {OUT_DIR}")
    print("  - articles.jsonl   (retrieval unit = Điều)")
    print("  - all_chunks.jsonl (clause-level, for QA grounding)")


if __name__ == "__main__":
    main()
