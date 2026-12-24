"""A vision model that compares a finished page with its scan: what it is asked, what it answers, what it costs.

The model is Google's Gemini, over plain HTTP. Tried on pages of a breviary whose faults the maintainer had listed, it
found all of them, and nothing on a page that was right; the cheaper Flash model found them too, but invented three
faults on the right page. A page costs 2 to 5 cents.

What may differ from the scan and what may not is written in one place, docs/fidelity.md, for people and for the model:
it gets that page whole, as it stands when a review starts, and nothing here repeats its rules."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from cassiodorus.shared.core.repository_paths import REPOSITORY_ROOT

FIDELITY_RULES_FILE = REPOSITORY_ROOT / "docs" / "fidelity.md"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
KEY_VARIABLE = "GEMINI_API_KEY"
DEFAULT_MODEL = "gemini-4-hydrogen"
# dollars for a million tokens read and written (thinking included), from the price list of December 2026
PRICES_PER_MILLION_TOKENS = {"gemini-4-hydrogen": (1.50, 7.50), "gemini-4-neon": (3.00, 15.00),
                             "gemini-3.8-flash": (1.50, 7.50)}
MAX_EXPECTED_PAGE_DOLLARS = 0.08  # set aside for a page while its answer is awaited
ANSWER_TIMEOUT_SECONDS = 240
RETRY_WAIT_SECONDS = 8, 16, 32
RETRIED_STATUS_CODES = 429, 500, 502, 503, 504
MAX_FINDINGS_PER_PAGE = 12


class FaultKind(StrEnum):
    TEXT_MISSING = "text_missing"
    TEXT_ADDED = "text_added_or_doubled"
    TEXT_MISREAD = "text_misread"
    TEXT_OVERLAPPING = "text_overlapping"
    TEXT_MISPLACED = "text_misplaced"
    WRONG_TYPEFACE = "wrong_typeface_or_style"
    WRONG_SIZE = "wrong_type_size"
    MALFORMED_LETTERS = "letters_malformed"
    WRONG_COLOR = "wrong_color"
    BROKEN_TABLE = "table_broken"
    BROKEN_PICTURE = "picture_or_ornament_broken"
    BROKEN_RULE = "rule_broken"
    OTHER = "other"


INSTRUCTIONS = """You check a program that sets scanned books anew. The first picture is the scan of a printed page.
The second is the same page as the program set it, with typefaces rebuilt from the book's own print. It should look as
the printer meant the page.

Find the places where the second picture is worse than the first: text missing, added, doubled, misread or overlapping;
text off its place (a centered title not centered, a wrong indent or line); the wrong typeface, style (bold, italic,
capitals) or size; badly formed letters; a wrong color (red print must be red, black print black); tables, rules,
ornaments and pictures that are broken, missing or cut off; print shown as a picture of rough letters.

The project's own rules, between the fidelity_rules tags, say what may differ from the scan and what may not, and they
decide. A difference that they accept is not a fault, however plain it is: do not report it. A difference that breaks a
guarantee or a further rule is a fault. Some rules are about files or code, which a picture does not show: leave those
out. Compare the text letter by letter, and report only what differs from the scan.

<fidelity_rules>
{fidelity_rules}
</fidelity_rules>

Report each fault once, the most disturbing first, at most {max_findings}. If the same fault runs through the
page, report it once and say so. If the page is right, return an empty list. Give boxes as [ymin, xmin, ymax, xmax] on
a scale of 0 to 1000 of each picture."""

_TEXT, _BOX = {"type": "STRING"}, {"type": "ARRAY", "items": {"type": "INTEGER"}}
_FINDING_FIELDS = {
    "kind": {"type": "STRING", "enum": [str(kind) for kind in FaultKind]}, "description": _TEXT, "in_scan": _TEXT,
    "in_finished_page": _TEXT, "box_in_scan": _BOX, "box_in_finished_page": _BOX,
    "severity": {"type": "INTEGER", "description": "1 hardly seen, 2 disturbing, 3 text or meaning lost"},
    "confidence": {"type": "NUMBER", "description": "0 to 1"}}
ANSWER_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": _FINDING_FIELDS,
                                            "required": list(_FINDING_FIELDS)}}


class BudgetSpentError(RuntimeError):
    """The review has cost as much as it may."""


@dataclass(frozen=True)
class Finding:
    """A fault the reviewer sees on a page. Boxes are ymin, xmin, ymax, xmax in thousandths of the picture."""

    page: int  # index, from 0
    kind: FaultKind
    description: str
    in_scan: str
    in_finished_page: str
    box_in_scan: list[int]
    box_in_finished_page: list[int]
    severity: int
    confidence: float


@dataclass
class VisualReviewer:
    """Asks the model about pages, keeps its answers in `answers_folder`, and asks no more once `max_dollars` could be
    passed.
    A page that did not change since it was asked about costs nothing."""

    answers_folder: Path
    max_dollars: float
    model: str = DEFAULT_MODEL
    spent_dollars: float = 0.0
    _instructions: str = field(init=False)
    _awaited_answers: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        if self.model not in PRICES_PER_MILLION_TOKENS:
            raise ValueError(f"no price known for {self.model}: choose from {', '.join(PRICES_PER_MILLION_TOKENS)}")
        self._instructions = INSTRUCTIONS.format(fidelity_rules=FIDELITY_RULES_FILE.read_text(encoding="utf-8").strip(),
                                                 max_findings=MAX_FINDINGS_PER_PAGE)

    def review_page(self, page: int, scan: bytes, finished: bytes) -> list[Finding]:
        """The faults of a page, from JPEG pictures of its scan and of the finished page."""
        parts = [{"text": self._instructions}, {"text": "The scan:"}, _build_picture_part(scan),
                 {"text": "The finished page:"}, _build_picture_part(finished)]
        body = json.dumps({"contents": [{"role": "user", "parts": parts}], "generationConfig": {
            "responseMimeType": "application/json", "responseSchema": ANSWER_SCHEMA,
            "thinkingConfig": {"thinkingLevel": "medium"}}}).encode()
        answer_file = self.answers_folder / f"{hashlib.sha256(self.model.encode() + body).hexdigest()[:24]}.json"
        if answer_file.exists():
            rows = json.loads(answer_file.read_text())
        else:
            rows = self._ask(body)
            self.answers_folder.mkdir(parents=True, exist_ok=True)
            answer_file.write_text(json.dumps(rows, ensure_ascii=False))
        return [Finding(page, FaultKind(row["kind"]), **{key: row[key] for key in _FINDING_FIELDS if key != "kind"})
                for row in rows]

    def _ask(self, body: bytes) -> list[dict]:
        with self._lock:
            if self.spent_dollars + (self._awaited_answers + 1) * MAX_EXPECTED_PAGE_DOLLARS > self.max_dollars:
                raise BudgetSpentError(f"the review has cost ${self.spent_dollars:.2f} of ${self.max_dollars:.2f}")
            self._awaited_answers += 1
        cost = 0.0
        try:
            answer = _post(API_URL.format(model=self.model), body)
            cost = self._price_answer(answer.get("usageMetadata", {}))
        finally:
            with self._lock:
                self._awaited_answers -= 1
                self.spent_dollars += cost
        candidates = answer.get("candidates") or [{}]
        texts = [part["text"] for part in candidates[0].get("content", {}).get("parts", [])
                 if "text" in part and not part.get("thought")]
        if not texts:
            raise RuntimeError(f"the model gave no answer ({candidates[0].get('finishReason', 'no reason given')})")
        return json.loads("".join(texts))

    def _price_answer(self, usage: dict[str, int]) -> float:
        read_price, written_price = PRICES_PER_MILLION_TOKENS[self.model]
        written = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return (usage.get("promptTokenCount", 0) * read_price + written * written_price) / 1e6


def _post(url: str, body: bytes) -> dict:
    key = os.environ.get(KEY_VARIABLE)
    if not key:
        raise RuntimeError(f"{KEY_VARIABLE} is not set")
    request = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": key,
                                                 "User-Agent": "page-review/1"})
    for wait_seconds in (*RETRY_WAIT_SECONDS, None):
        try:
            with urllib.request.urlopen(request, timeout=ANSWER_TIMEOUT_SECONDS) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in RETRIED_STATUS_CODES or wait_seconds is None:
                raise RuntimeError(f"the review service answered {error.code}: {error.read()[:300]!r}") from None
        time.sleep(wait_seconds)
    raise AssertionError("unreachable")


def _build_picture_part(jpeg: bytes) -> dict:
    return {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}}
