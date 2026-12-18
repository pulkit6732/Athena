"""Physical-page PDF indexing. All offsets address untouched extractor output."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

EMPIRICAL = re.compile(
    r"\b(test(?:ed|ing|s)?|measur\w*|observ\w*|validat\w*|calibrat\w*|"
    r"demonstrat\w*|deploy\w*|recorded|computed|simulated|compar\w*|"
    r"evaluat\w*|achieved|collected|installed|verified)\b", re.I)
TRL = re.compile(r"\b(?:TRL\s*[-:]?\s*[1-9]|(?:technology\s+)?readiness\s+level\s+"
                 r"(?:[1-9]|one|two|three|four|five|six|seven|eight|nine))\b", re.I)
SECTION_PATTERNS = (
    ("references_or_ack", r"^(?:references(?: cited)?|acknowledg\w*|bibliography)\s*$"),
    ("abstract_or_summary", r"^(?:abstract|summary|executive summary|conclusions)\s*$"),
    ("limitations_or_beta", r"^(?:.*limitations.*|.*beta.*|.*forecasting.*)\s*$"),
    ("results_or_validation", r"^(?:.*calibration results.*|.*validation results.*|results|.*model performance.*)\s*$"),
    ("methods_or_design", r"^(?:methods.*|.*design.*|.*model calibration.*|.*installation.*|.*requirements.*)\s*$"),
)


@dataclass(frozen=True)
class VerbatimSpan:
    document_id: str
    physical_page: int
    start_char: int
    end_char: int
    raw_slice: str
    is_bare_trl_assertion: bool
    section_type: str
    is_table: bool = False

    def serialize(self, page_text: str) -> dict:
        assert self.raw_slice == page_text[self.start_char:self.end_char]
        return asdict(self)


@dataclass(frozen=True)
class PhysicalPage:
    document_id: str
    physical_page: int
    raw_text: str
    empty_or_scanned: bool
    spans: tuple[VerbatimSpan, ...]


def _ranges(text: str):
    """Sentences plus overlapping word-bounded windows for long prose/table blocks."""
    boundaries = [0]
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n[ \t]*\n", text):
        prefix = text[max(0, match.start() - 12):match.start()]
        if not re.search(r'(?:U\.S\.|fig\.|e\.g\.|i\.e\.|et al\.|\b[A-Z]\.)$', prefix):
            boundaries.append(match.end())
    for heading in re.finditer(r'(?m)^(?:Introduction|Abstract|Summary|Purpose and Scope|Discussion[^\r\n]{0,90})[ \t]*\r?$', text):
        boundaries.extend((heading.start(), heading.end()))
    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))
    seen = set()
    for lo, hi in zip(boundaries, boundaries[1:]):
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
        starts = [lo]
        if hi - lo > 360:
            cursor = lo + 220
            while cursor < hi - 45:
                match = re.search(r"\s+", text[cursor:hi])
                if match is None:
                    break
                start = cursor + match.end()
                starts.append(start)
                cursor = start + 220
        for start in starts:
            end = min(hi, start + 360)
            if end < hi:
                cut = text.rfind(" ", start + 45, end)
                nl = text.rfind("\n", start + 45, end)
                end = max(cut, nl, start + 45)
            while end > start and text[end - 1].isspace():
                end -= 1
            if 1 <= end - start <= 360 and (start, end) not in seen:
                seen.add((start, end))
                yield start, end


def index_page(document_id: str, number: int, text: str) -> PhysicalPage:
    sections = [(0, "methods_or_design")]
    for line in re.finditer(r"[^\n]+", text):
        heading = re.sub(r"\s+", " ", line.group()).strip()
        if len(heading) > 110:
            continue
        for kind, pattern in SECTION_PATTERNS:
            if re.fullmatch(pattern, heading, re.I):
                sections.append((line.start(), kind))
                break
    spans = []
    for start, end in _ranges(text):
        raw = text[start:end]
        kind = next(kind for offset, kind in reversed(sections) if offset <= start)
        empirical = bool(EMPIRICAL.search(raw))
        no_trl = TRL.sub("", raw)
        metric = bool(re.search(r"\d+(?:\.\d+)?\s*(?:%|percent|ft|mm|seconds|locations)\b", no_trl, re.I))
        span = VerbatimSpan(document_id, number, start, end, raw,
                            bool(TRL.search(raw)) and not (empirical or metric), kind,
                            bool(re.search(r"\btable\s+\d|\n[^\n]*\d[^\n]*\n[^\n]*\d", raw, re.I)))
        assert span.raw_slice == text[span.start_char:span.end_char]
        spans.append(span)
    return PhysicalPage(document_id, number, text,
                        len(re.sub(r"\s", "", text)) < 30, tuple(spans))


def extract_document(document: dict) -> tuple[tuple[PhysicalPage, ...], str]:
    path = Path(document["path"])
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    texts = None
    if pdfium is not None:
        try:
            with pdfium.PdfDocument(str(path)) as pdf:
                texts = []
                for i in range(len(pdf)):
                    page = pdf[i]
                    try:
                        text_page = page.get_textpage()
                        try:
                            texts.append(text_page.get_text_range())
                        finally:
                            text_page.close()
                    finally:
                        page.close()
        except Exception:
            # PDFium can reject a PDF that pypdf can read. Never mix backends within a PDF.
            texts = None
    if texts is None:
        from pypdf import PdfReader
        reader = PdfReader(path)
        try:
            texts = [page.extract_text() or "" for page in reader.pages]
        finally:
            reader.close()
        backend = "pypdf"
    else:
        backend = "pypdfium2"
    if len(texts) != document["page_count"]:
        raise ValueError("PDF physical page count differs from case metadata")
    return tuple(index_page(document["document_id"], n, text)
                 for n, text in enumerate(texts, 1)), backend
