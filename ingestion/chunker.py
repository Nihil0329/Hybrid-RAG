import re
from typing import List
from dataclasses import dataclass


@dataclass
class Chunk:
    content: str
    metadata: dict
    word_count: int
    has_code_block: bool
    has_table: bool


def _extract_title(text: str, default: str = "payflow-api.txt") -> str:
    """Extract a concise document title from the first markdown heading if present."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title and len(title) <= 120:
                return title
        elif stripped:
            break
    return default


def _split_long_block(content: str, max_words: int) -> List[str]:
    """Fallback paragraph splitter for sections that still exceed max_words."""
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
    if not paragraphs:
        return []

    parts: List[str] = []
    current: List[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        if current and current_words + para_words > max_words:
            parts.append("\n\n".join(current))
            current = [para]
            current_words = para_words
        else:
            current.append(para)
            current_words += para_words

    if current:
        parts.append("\n\n".join(current))

    return parts


def split_by_headers(dataset: str, max_words: int = 400, doc_title: str | None = None) -> List[Chunk]:
    """Split markdown documentation into semantically coherent header-based chunks."""
    text = dataset.strip()
    if not text:
        return []

    resolved_title = doc_title or _extract_title(text)

    # Prefer splitting on H2 headers when present; otherwise split on H1 headers
    has_h2 = bool(re.search(r'^## ', text, re.MULTILINE))
    section_pattern = r'\n(?=## )' if has_h2 else r'\n(?=# )'
    raw_sections = [s.strip() for s in re.split(section_pattern, text) if s.strip()]

    # Merge a tiny document preamble (e.g. title + version metadata) into the first real section
    sections: List[str] = []
    for sec in raw_sections:
        cleaned = re.sub(r'\n?---\s*$', '', sec).strip()
        if not cleaned:
            continue
        if (
            len(sections) == 0
            and len(raw_sections) > 1
            and len(cleaned.split()) < 40
            and "### " not in cleaned
        ):
            sections.append(cleaned)
        elif (
            len(sections) == 1
            and len(sections[0].split()) < 40
            and "### " not in sections[0]
        ):
            sections[0] = f"{sections[0]}\n\n{cleaned}"
        else:
            sections.append(cleaned)

    chunks: List[Chunk] = []
    chunk_index = 0

    for part in sections:
        lines = part.split('\n')
        section_header = next(
            (ln.strip() for ln in lines if ln.strip().startswith('#')),
            lines[0].strip(),
        )
        # If preamble was merged into the first section, prefer the numbered/main section heading if present
        h1_headings = [ln.strip() for ln in lines if re.match(r'^#{1,2}\s+', ln.strip())]
        if len(h1_headings) > 1:
            section_header = h1_headings[-1]
        section_title = section_header.lstrip('#').strip() if section_header.startswith('#') else section_header

        word_count = len(part.split())

        if word_count > max_words:
            h3_parts = [p.strip() for p in re.split(r'\n(?=### )', part) if p.strip()]
            for h3_part in h3_parts:
                h3_first = h3_part.split('\n', 1)[0].strip()
                subsection_title = h3_first.lstrip('#').strip() if h3_first.startswith('###') else ""

                # Preserve parent section header for subsection chunks
                sub_content = h3_part
                if subsection_title and not h3_part.startswith(section_header):
                    sub_content = f"{section_header}\n\n{h3_part}"

                for piece in _split_long_block(sub_content, max_words):
                    wc = len(piece.split())
                    chunks.append(Chunk(
                        content=piece,
                        metadata={
                            "doc_title": resolved_title,
                            "section_title": section_title,
                            "subsection_title": subsection_title,
                            "chunk_index": chunk_index,
                            "strategy": "semantic",
                            "word_count": wc,
                        },
                        word_count=wc,
                        has_code_block="```" in piece,
                        has_table="|---|" in piece,
                    ))
                    chunk_index += 1
        else:
            chunks.append(Chunk(
                content=part,
                metadata={
                    "doc_title": resolved_title,
                    "section_title": section_title,
                    "subsection_title": "",
                    "chunk_index": chunk_index,
                    "strategy": "semantic",
                    "word_count": word_count,
                },
                word_count=word_count,
                has_code_block="```" in part,
                has_table="|---|" in part,
            ))
            chunk_index += 1

    return chunks
    
    
    
    