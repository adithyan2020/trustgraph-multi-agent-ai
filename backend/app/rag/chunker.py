from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    section_heading: str
    text: str
    start_char: int
    end_char: int
    fingerprint: str


class HierarchicalDocumentChunker:
    """
    Sentence- and section-aware document chunker.

    Preserves markdown section headings, tracks exact character offsets for citation
    highlighting, applies sliding-window overlap across sentence boundaries, and
    deduplicates identical segments via SHA-256 fingerprints.
    """

    def __init__(self, target_words: int = 75, overlap_words: int = 15) -> None:
        if target_words < 15:
            raise ValueError("target_words must be at least 15")
        self.target_words = target_words
        self.overlap_words = min(overlap_words, target_words // 2)

    @staticmethod
    def content_hash(text: str) -> str:
        normalized = " ".join(text.strip().lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def _split_sections(self, content: str) -> List[tuple[str, str, int]]:
        lines = content.splitlines(keepends=True)
        sections: List[tuple[str, str, int]] = []
        current_heading = "Overview"
        buf: List[str] = []
        sec_start = 0
        cursor = 0

        for line in lines:
            stripped = line.strip()
            match = HEADING_RE.match(stripped)
            if match:
                if buf:
                    body = "".join(buf).strip()
                    if body:
                        sections.append((current_heading, body, sec_start))
                    buf = []
                current_heading = match.group(2).strip()
                sec_start = cursor + len(line)
            else:
                if not buf and not stripped:
                    sec_start = cursor + len(line)
                else:
                    buf.append(line)
            cursor += len(line)

        if buf:
            body = "".join(buf).strip()
            if body:
                sections.append((current_heading, body, sec_start))

        return sections or [("Overview", content.strip(), 0)]

    def chunk(self, content: str) -> List[TextChunk]:
        sections = self._split_sections(content)
        results: List[TextChunk] = []
        seen_fingerprints: set[str] = set()
        chunk_idx = 0

        for heading, body, base_offset in sections:
            sentences = [s.strip() for s in SENTENCE_BOUNDARY_RE.split(body) if s.strip()]
            if not sentences:
                continue

            cur_sents: List[str] = []
            cur_words = 0
            local_cursor = 0

            for sent in sentences:
                sent_words = len(sent.split())
                if cur_sents and (cur_words + sent_words > self.target_words):
                    chunk_text = " ".join(cur_sents).strip()
                    fp = self.content_hash(chunk_text)
                    if fp not in seen_fingerprints:
                        seen_fingerprints.add(fp)
                        start = base_offset + max(0, body.find(cur_sents[0], local_cursor))
                        end = start + len(chunk_text)
                        results.append(
                            TextChunk(
                                chunk_index=chunk_idx,
                                section_heading=heading,
                                text=chunk_text,
                                start_char=start,
                                end_char=end,
                                fingerprint=fp,
                            )
                        )
                        chunk_idx += 1
                        local_cursor = max(local_cursor, start - base_offset)

                    overlap: List[str] = []
                    ov_words = 0
                    for prev in reversed(cur_sents):
                        pw = len(prev.split())
                        if ov_words + pw > self.overlap_words and overlap:
                            break
                        overlap.insert(0, prev)
                        ov_words += pw
                    cur_sents = overlap
                    cur_words = ov_words

                cur_sents.append(sent)
                cur_words += sent_words

            if cur_sents:
                chunk_text = " ".join(cur_sents).strip()
                fp = self.content_hash(chunk_text)
                if fp not in seen_fingerprints:
                    seen_fingerprints.add(fp)
                    start = base_offset + max(0, body.find(cur_sents[0], local_cursor))
                    end = start + len(chunk_text)
                    results.append(
                        TextChunk(
                            chunk_index=chunk_idx,
                            section_heading=heading,
                            text=chunk_text,
                            start_char=start,
                            end_char=end,
                            fingerprint=fp,
                        )
                    )
                    chunk_idx += 1

        return results
