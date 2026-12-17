"""Layer 1 of prompt-injection defense: reject suspicious input before the LLM call."""
import re

_SUSPICIOUS_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)",
    r"disregard\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)",
    r"system\s+prompt",
    r"you\s+are\s+now",
    r"forget\s+(all\s+|your\s+)?(instructions|rules)",
    r"reveal\s+(your|the)\s+(prompt|instructions)",
    r"developer\s+message",
    r"</?\s*external_data\s*>",  # attempt to break out of the data delimiter
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _SUSPICIOUS_PATTERNS]


def is_suspicious(text: str) -> bool:
    normalized = " ".join(text.split())  # collapse whitespace/newlines tricks
    return any(p.search(normalized) for p in _COMPILED)
