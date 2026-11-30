"""Text extraction and NLP preprocessing utilities for resumes and job descriptions."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Union

import PyPDF2

try:
    import pdfplumber
except ImportError:  # pragma: no cover - optional fallback
    pdfplumber = None

try:
    import docx
except ImportError:  # pragma: no cover - optional fallback
    docx = None

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem import WordNetLemmatizer
except ImportError:  # pragma: no cover - optional fallback
    nltk = None
    nltk_stopwords = None
    WordNetLemmatizer = None

try:
    import spacy
except ImportError:  # pragma: no cover - optional fallback
    spacy = None

# Deterministic fallback English stopwords so preprocessing works completely offline.
DEFAULT_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "etc", "also", "using", "used", "use",
})

_STOPWORDS_CACHE: frozenset[str] | None = None
_SPACY_NLP = None


def get_stopwords() -> frozenset[str]:
    """Return English stopwords from NLTK if available locally, else built-in fallback."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE

    if nltk_stopwords is not None:
        try:
            words = set(nltk_stopwords.words("english"))
            words.update({"etc", "also", "using", "used"})
            _STOPWORDS_CACHE = frozenset(words)
            return _STOPWORDS_CACHE
        except LookupError:
            pass

    _STOPWORDS_CACHE = DEFAULT_STOPWORDS
    return _STOPWORDS_CACHE


def get_spacy_nlp():
    """Return a cached spaCy pipeline (blank English if en_core_web_sm is not downloaded)."""
    global _SPACY_NLP
    if _SPACY_NLP is not None:
        return _SPACY_NLP
    if spacy is None:
        return None
    try:
        _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    except Exception:
        _SPACY_NLP = spacy.blank("en")
    return _SPACY_NLP


def _read_bytes(file_or_path: Union[str, Path, BinaryIO]) -> bytes:
    """Read raw bytes from a filesystem path or binary file-like object."""
    if isinstance(file_or_path, (str, Path)):
        return Path(file_or_path).read_bytes()
    if hasattr(file_or_path, "seek"):
        file_or_path.seek(0)
    data = file_or_path.read()
    if hasattr(file_or_path, "seek"):
        file_or_path.seek(0)
    if isinstance(data, str):
        return data.encode("utf-8", errors="ignore")
    return data


def extract_text_from_pdf(file_or_path: Union[str, Path, BinaryIO]) -> str:
    """Extract text from a PDF using pdfplumber with PyPDF2 fallback."""
    raw_bytes = _read_bytes(file_or_path)
    if not raw_bytes:
        return ""

    extracted_pages: list[str] = []
    if pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        extracted_pages.append(page_text)
        except Exception:
            extracted_pages = []

    if not extracted_pages:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(raw_bytes))
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    extracted_pages.append(page_text)
        except Exception:
            return ""

    return "\n".join(extracted_pages).strip()


def extract_text_from_docx(file_or_path: Union[str, Path, BinaryIO]) -> str:
    """Extract paragraph and table text from a DOCX file."""
    if docx is None:
        raise ImportError("python-docx is required to extract text from .docx files.")
    raw_bytes = _read_bytes(file_or_path)
    document = docx.Document(io.BytesIO(raw_bytes))
    chunks: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                chunks.append(row_text)
    return "\n".join(chunks).strip()


def extract_text(file_or_path: Union[str, Path, BinaryIO], filename: str | None = None) -> str:
    """Extract raw text from PDF, DOCX, or TXT inputs uniformly."""
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        ext = path.suffix.lower()
    else:
        inferred_name = filename or getattr(file_or_path, "name", "")
        ext = Path(inferred_name).suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_or_path)
    if ext == ".docx":
        return extract_text_from_docx(file_or_path)

    raw_bytes = _read_bytes(file_or_path)
    return raw_bytes.decode("utf-8", errors="ignore").strip()


def normalize_for_skill_matching(text: str) -> str:
    """Normalize whitespace and casing while preserving tech symbols (+, #, ., /)."""
    if not text:
        return ""
    cleaned = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2022", " ")
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[\r\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = False) -> str:
    """Clean and normalize resume/JD text for NLP vectorization and ML classification.

    Preserves important technical tokens such as c++, c#, .net, node.js, and tcp/ip
    while removing URLs, noisy punctuation, and optional stopwords.
    """
    if not text:
        return ""

    normalized = normalize_for_skill_matching(text)
    # Remove email addresses and phone-like digit runs while keeping short numbers/tech versions.
    normalized = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", normalized)
    normalized = re.sub(r"\+?\d[\d\s().-]{7,}\d", " ", normalized)

    # Keep alphanumeric tokens and meaningful tech characters (+, #, /, -, .) inside tokens.
    tokens = re.findall(r"[a-z]+\+\+|[a-z]+#|[a-z0-9]+(?:[+#./-][a-z0-9]+)*", normalized)

    stop_words = get_stopwords() if remove_stopwords else frozenset()
    nlp = get_spacy_nlp() if lemmatize else None

    lemmatizer = None
    if lemmatize and nlp is None and WordNetLemmatizer is not None:
        try:
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("running")
        except LookupError:
            lemmatizer = None

    filtered: list[str] = []
    for tok in tokens:
        tok = tok.strip(".-/")
        if not tok or tok.isdigit():
            continue
        if tok in stop_words:
            continue
        if lemmatizer is not None and tok.isalpha():
            tok = lemmatizer.lemmatize(tok)
        filtered.append(tok)

    text_out = " ".join(filtered)
    if lemmatize and nlp is not None and getattr(nlp, "pipe_names", []):
        doc = nlp(text_out)
        text_out = " ".join(
            t.lemma_.lower() for t in doc if not t.is_space and t.lemma_.lower() not in stop_words
        )
    return text_out

