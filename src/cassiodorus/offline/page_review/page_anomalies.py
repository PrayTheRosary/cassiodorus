"""What looks wrong on each page of a finished book, by measurement alone, and which pages are worth a look.

Each kind of anomaly gives every page an amount (square points of missing print, pairs of overlapping words), and the
amounts of two kinds do not compare. So pages are chosen kind by kind in turn, the worst page of each first: a review of
twenty pages sees every kind of fault, not twenty times the commonest. A few pages are drawn at random, to find
what no measurement sees."""

from __future__ import annotations

import html
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from .page_pictures import draw_finished_page, find_master, read_picture

MISSING, ADDED, DISPLACED = "print missing", "print added", "print out of place"
OVERLAPPING, UNUSUAL_TYPE = "words over each other", "unusual type"
CHANGED_COLOR, UNREAD, DOUBTFUL = "color lost or added", "blocks not read", "doubtful words"
RANDOM_PAGE = "drawn at random"

RARE_FONT_SHARE = 0.01  # of the book's small letters: a font and size with fewer is unusual
MIN_LETTERS_FOR_TYPE = 40  # small letters in unusual type for a page to be listed
COLOR_DPI = 60  # resolution at which the pages' colors are compared
MIN_COLOR_CHROMA = 28  # distance in hue (Lab's a and b) of colored ink from gray and from the page's paper
MIN_COLORED_SHARE = 0.0008  # of the page: less colored ink is a stamp or noise
MIN_COLOR_CHANGE = 0.35  # share of the colored ink that is lost or added
# a line that stands nearer than this share of its height below another stands over it: a line as large or larger,
MIN_LINE_DISTANCE = 0.68
MIN_SMALLER_LINE_DISTANCE = 0.5  # and a smaller one, whose letters reach less far up
PDF_TEXT_ZOOM = 2  # pdftohtml gives places in whole numbers: half points
MIN_SHARED_WIDTH = 0.3  # share of the narrower word's width that lies over the other word
FULL_SCORE_QUANTILE = 0.9  # a page worse than this share of the pages with a kind of anomaly gets its full score


@dataclass(frozen=True)
class PrintedText:
    """A piece of text as the finished PDF has it."""

    text: str
    left: float  # points
    top: float
    width: float
    height: float
    font: str  # family and size: "Cassiodorus-s0 10"


@dataclass
class RankedPage:
    page: int  # index, from 0
    score: float
    amounts: dict[str, float] = field(default_factory=dict)  # kind of anomaly -> amount


@dataclass(frozen=True)
class ChosenPage:
    page: int
    reason: str  # the kind of anomaly it was chosen for


def measure_anomalies(work_folder: Path, pdf: Path, workers: int = 1) -> dict[str, dict[int, float]]:
    """Kind of anomaly -> page index -> amount, for the pages that have any. Needs `cassiodorus typeset` to have run."""
    report_folder = work_folder / "out" / "report"
    differences = json.loads((report_folder / "finished-pages.json").read_text())
    report = json.loads((report_folder / "report.json").read_text())
    texts = read_pdf_text(pdf)
    unread = Counter(region["page"] for region in report["fallback_regions"] if region["type"] != "figure")
    crowded = {row["page"]: len(row["words"]) for row in report["ink"].get("crowded_words", [])}
    anomalies = {
        MISSING: {row["page"]: row["ink_pt2"] for row in differences["missing"]},
        ADDED: {row["page"]: row["ink_pt2"] for row in differences["added"]},
        DISPLACED: {row["page"]: row["pieces"] for row in differences["displaced"]},
        OVERLAPPING: {i: len(pairs) for i, page in enumerate(texts) if (pairs := find_overlapping_words(page))},
        UNUSUAL_TYPE: find_unusual_type(texts),
        CHANGED_COLOR: _find_changed_colors(work_folder, pdf, len(texts), workers),
        UNREAD: dict(unread),
        DOUBTFUL: crowded,
    }
    return {kind: {page: float(amount) for page, amount in pages.items()} for kind, pages in anomalies.items()}


def rank_pages(anomalies: dict[str, dict[int, float]]) -> list[RankedPage]:
    """Every page with an anomaly, the worst first. Each kind counts up to 1, whatever its unit."""
    ranked: dict[int, RankedPage] = {}
    for kind, amounts in anomalies.items():
        if not amounts:
            continue
        full_amount = float(np.quantile(list(amounts.values()), FULL_SCORE_QUANTILE))
        for page, amount in amounts.items():
            row = ranked.setdefault(page, RankedPage(page, 0.0))
            row.score += min(amount / full_amount, 1.0)
            row.amounts[kind] = round(amount, 2)
    return sorted(ranked.values(), key=lambda row: (-row.score, row.page))


def choose_pages(anomalies: dict[str, dict[int, float]], page_count: int, count: int, random_count: int,
                 seed: int = 0) -> list[ChosenPage]:
    """`count` pages: the worst of each kind in turn, and `random_count` of them drawn from the pages left. The same
    book gives the same pages, and a larger count adds to those of a smaller one's kinds."""
    queues = {kind: sorted(amounts, key=lambda page: (-amounts[page], page)) for kind, amounts in anomalies.items()}
    chosen: dict[int, ChosenPage] = {}
    while len(chosen) < count - random_count and any(queues.values()):
        for kind, queue in queues.items():
            while queue and queue[0] in chosen:
                queue.pop(0)
            if queue and len(chosen) < count - random_count:
                page = queue.pop(0)
                chosen[page] = ChosenPage(page, kind)
    pages_left = [page for page in range(page_count) if page not in chosen]
    random.Random(seed).shuffle(pages_left)
    return [*chosen.values(), *(ChosenPage(page, RANDOM_PAGE) for page in pages_left[:max(count - len(chosen), 0)])]


def read_pdf_text(pdf: Path) -> list[list[PrintedText]]:
    """The text of every page with its place, font and size (Poppler)."""
    output = subprocess.run(["pdftohtml", "-xml", "-i", "-stdout", "-zoom", str(PDF_TEXT_ZOOM), str(pdf)], capture_output=True,
                            check=True).stdout.decode("utf-8", "replace")
    pages: list[list[PrintedText]] = []
    fonts: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("<page "):
            pages.append([])
        elif "<fontspec " in line:
            values = dict(re.findall(r'(\w+)="([^"]*)"', line))
            fonts[values["id"]] = f"{values['family'].partition('+')[2] or values['family']} {values['size']}"
        elif line.startswith("<text ") and (match := re.match(r"<text ([^>]*)>(.*)</text>", line)):
            values = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
            text = html.unescape(re.sub(r"<[^>]*>", "", match.group(2)))
            left, top, width, height = (float(values[key]) / PDF_TEXT_ZOOM
                                        for key in ("left", "top", "width", "height"))
            pages[-1].append(PrintedText(text, left, top, width, height, fonts.get(values["font"], "")))
    return pages


def find_overlapping_words(texts: list[PrintedText]) -> list[tuple[str, str]]:
    """Pairs of texts that stand over each other nearer than their letters are high."""
    texts = sorted((text for text in texts if len(text.text.strip()) > 1), key=lambda text: text.top + text.height)
    tallest = max((text.height for text in texts), default=0.0)
    pairs = []
    for i, upper in enumerate(texts):
        for lower in texts[i + 1:]:
            distance = lower.top + lower.height - upper.top - upper.height
            if distance > tallest:
                break
            if distance > lower.height * (MIN_LINE_DISTANCE if lower.height >= 0.98 * upper.height
                                          else MIN_SMALLER_LINE_DISTANCE):
                continue
            shared = min(upper.left + upper.width, lower.left + lower.width) - max(upper.left, lower.left)
            if shared > MIN_SHARED_WIDTH * min(upper.width, lower.width):
                pairs.append((upper.text, lower.text))
    return pairs


def find_unusual_type(texts: list[list[PrintedText]]) -> dict[int, float]:
    """Page -> small letters set in a font and size that the book hardly uses: a title's type in running text."""
    letters_by_font: Counter[str] = Counter()
    letters_by_page: dict[int, Counter[str]] = defaultdict(Counter)
    for page, page_texts in enumerate(texts):
        for text in page_texts:
            letters = sum(character.islower() for character in text.text)
            letters_by_font[text.font] += letters
            letters_by_page[page][text.font] += letters
    rare_fonts = {font for font, letters in letters_by_font.items()
                  if letters < RARE_FONT_SHARE * letters_by_font.total()}
    amounts = {page: sum(letters for font, letters in fonts.items() if font in rare_fonts)
               for page, fonts in letters_by_page.items()}
    return {page: amount for page, amount in amounts.items() if amount >= MIN_LETTERS_FOR_TYPE}


def measure_colored_share(picture: np.ndarray) -> float:
    """Share of the page (blue, green, red) that is printed in a color: neither its paper's tone nor gray. Black ink on
    yellowed paper differs from the paper in hue as well."""
    hue = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    paper, gray = np.median(hue.reshape(-1, 2), axis=0), 128.0
    distances = [np.hypot(*np.moveaxis(hue - tone, -1, 0)) for tone in (paper, gray)]
    return float((np.minimum(*distances) > MIN_COLOR_CHROMA).mean())


def _find_changed_colors(work_folder: Path, pdf: Path, page_count: int, workers: int) -> dict[int, float]:
    """Page -> share of its colored ink that the finished page lost, or shows and the scan does not."""
    def compare(page: int) -> float:
        master = find_master(work_folder, page)
        if master is None:
            return 0.0
        finished = draw_finished_page(pdf, page, COLOR_DPI)
        scan = cv2.resize(read_picture(master), finished.shape[1::-1], interpolation=cv2.INTER_AREA)
        before, after = measure_colored_share(scan), measure_colored_share(finished)
        larger = max(before, after)
        return abs(before - after) / larger if larger >= MIN_COLORED_SHARE else 0.0

    changes = map_pages(workers, "colors", range(page_count), compare)
    return {page: change for page, change in enumerate(changes) if change >= MIN_COLOR_CHANGE}
