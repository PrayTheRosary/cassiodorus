"""Skeleton tests: model round trip, routing, font-loop control flow, writers, and a full fake run."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
import xml.etree.ElementTree as ET
from pathlib import Path

from cassiodorus.stages.first_read.reader_routing import Router
from cassiodorus.shared.core.run_profiles import BackendKind, get_profile
from cassiodorus.stages.emit import convert_book_to_latex, convert_page_to_alto, escape_tex
from cassiodorus.offline.evaluation.scoring import compute_cer, compute_wer
from cassiodorus.shared.model import (
    Book, Box, Font, Glyph, Page, PageImages, Region, RegionType, TextStyle, WordRef, build_book_from_dict,
    convert_book_to_dict,
)
from cassiodorus.shared.core.network_guard import NetworkBlockedError, block_network
from cassiodorus.pipeline import STAGES, run_pipeline
from cassiodorus.shared.text.writing_systems import split_graphemes, has_mixed_scripts, find_text_script, to_script
from cassiodorus.shared.core.run_settings import parse_settings
from cassiodorus.shared.core.stage_runner import RunEnvironment
from cassiodorus.stages.first_read.doubtful_blocks import DOUBTFUL_BLOCKS
from cassiodorus.stages.first_read.first_read_stage import read_text
from cassiodorus.stages.first_read.script_boundaries import find_misread_words, reread_words
from cassiodorus.stages.special_blocks.find_initials import DROP_CAPS, write_drop_caps
from cassiodorus.stages.special_blocks.special_blocks_stage import set_special_blocks_apart
from cassiodorus.toolkit import Toolkit
from cassiodorus.stages.font_loop.loop_control import (
    ClusterChanges,
    LabelPolicy,
    LabelChanges,
    LineMatch,
    FontLoopParts,
    run_font_loop,
)
from cassiodorus.shared.core.workspace import Workspace

from fakes import FakeLayout, FakeRecognizer, make_line, write_scans

ALTO = "{http://www.loc.gov/standards/alto/ns-v4#}"


def sample_book() -> Book:
    page = Page(0, 2400, 3600, 400.0, PageImages("pages/0000/master.png"), label="12")
    region = Region("r0", RegionType.TEXT, Box(200, 300, 2000, 200), reading_order=0, script="Latn")
    region.lines = [make_line("l0", ["Hello", "wor-"], 200, 300), make_line("l1", ["ld", "%", "$5"], 200, 400)]
    region.lines[0].line_end = region.lines[0].line_end.WORD_BREAK
    page.regions = [region]
    return Book("b1", "source.pdf", "0" * 64, pages=[page])


class ModelTest(unittest.TestCase):
    def test_round_trip(self):
        book = sample_book()
        again = build_book_from_dict(json.loads(json.dumps(convert_book_to_dict(book))))
        self.assertEqual(again, book)

    def test_graphemes_keep_stacked_marks(self):
        self.assertEqual(split_graphemes("Tiếng"), ["T", "i", "ế", "n", "g"])
        self.assertEqual(split_graphemes("ᾧ"), ["ᾧ"])
        self.assertEqual(len(split_graphemes("בְּרֵאשִׁית")), 6)  # 6 letters, points attached


class ScriptTextTest(unittest.TestCase):
    def test_script_from_text(self):
        self.assertEqual([find_text_script(t) for t in ("Paris", "Москва", "λόγος", "שָׁלוֹם", "1850")],
                         ["Latn", "Cyrl", "Grek", "Hebr", None])

    def test_lookalikes_resolve_to_the_words_script(self):
        latin_with_cyrillic_o = "M\u043eskva"
        self.assertTrue(has_mixed_scripts(latin_with_cyrillic_o))
        self.assertEqual(to_script(latin_with_cyrillic_o, "Latn"), "Moskva")
        self.assertEqual(to_script("Mocквa", "Cyrl"), "Москва")
        self.assertEqual(to_script(latin_with_cyrillic_o, "Latf"), "Moskva")  # Fraktur resolves as Latin
        self.assertEqual(to_script("Mocква", "Latn"), "Mocквa")  # к and в have no Latin look-alike


class EvaluationTest(unittest.TestCase):
    def test_rates(self):
        self.assertEqual(compute_cer("abc", "abc"), 0.0)
        self.assertAlmostEqual(compute_cer("abcd", "abxd"), 0.25)
        self.assertAlmostEqual(compute_wer("the cat sat", "the hat sat"), 1 / 3)
        self.assertEqual(compute_cer("e\u0301", "é"), 0.0)  # NFC before comparing


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.page = Page(0, 100, 100, 300.0, PageImages("x"))
        self.region = Region("r", RegionType.TEXT, Box(0, 0, 10, 10), script="Latn")
        self.ws = Workspace(Path(tempfile.mkdtemp()))

    def test_local_profile_never_calls_api(self):
        local = FakeRecognizer("local", BackendKind.LOCAL, 0.5)
        api = FakeRecognizer("api", BackendKind.API, 0.99)
        self.assertIsNone(Router([api, local], get_profile("local")).read(self.page, self.region, self.ws))
        self.assertEqual(api.calls, 0)

    def test_escalates_only_when_unsure(self):
        local = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        api = FakeRecognizer("api", BackendKind.API, 0.99)
        routed = Router([api, local], ANY_BACKEND).read(self.page, self.region, self.ws)
        self.assertEqual((routed.tried, api.calls), (["local"], 0))
        local.confidence = 0.7
        routed = Router([api, local], ANY_BACKEND).read(self.page, self.region, self.ws)
        self.assertEqual(routed.tried, ["local", "api"])
        self.assertEqual(routed.read.provenance.backend, "api")


class NetGuardTest(unittest.TestCase):
    def test_blocks_connections(self):
        with block_network(), self.assertRaises(NetworkBlockedError):
            FakeRecognizer("leaky", BackendKind.LOCAL, 1.0, network=True).recognize(None, Region(
                "r", RegionType.TEXT, Box(0, 0, 1, 1)), None)


ANY_BACKEND = replace(get_profile("local"), name="any", allowed=frozenset(BackendKind))
POLICY = LabelPolicy(margin=0.02, min_support=20)


class Labeler:
    """Reports the scripted word changes, one list per pass, then none."""

    def __init__(self, rescripted=()):
        self.rescripted = iter(rescripted)
        self.seen_fonts: list[int] = []

    def assign(self, book, fonts, policy, workspace):
        self.seen_fonts.append(len(fonts))
        return LabelChanges([TextStyle("s0")], restyled=0, rescripted=next(self.rescripted, []))


class Glyphs:
    """Clusters that keep moving glyphs for the first `unsettled` passes."""

    def __init__(self, unsettled: int = 0):
        self.unsettled, self.seen = unsettled, []

    def refine(self, book, fonts, matches, iteration, workspace):
        self.seen.append((iteration, len(fonts), len(matches)))
        return ClusterChanges(3, moved=2 if iteration <= self.unsettled else 0)


class Builder:
    def build(self, book, style, iteration, workspace):
        return Font(f"f{iteration}", "Rebuilt", iteration=iteration)


class ScriptedComparer:
    """Returns one scripted match score per pass; the corrector advances it."""

    def __init__(self, scores):
        self.scores = iter(scores)
        self.value = next(self.scores)

    def compare(self, page, line, fonts, workspace):
        return LineMatch(line.id, self.value)


class ScriptedCorrector:
    def __init__(self, comparer, corrections):
        self.comparer, self.corrections = comparer, corrections

    def correct(self, book, matches, workspace):
        self.comparer.value = next(self.comparer.scores, 1.0)
        return self.corrections


class FontLoopTest(unittest.TestCase):
    def loop(self, scores, corrections, labeler=None, reread=None, glyphs=None, fonts_each_pass=True):
        comparer = ScriptedComparer(scores)
        parts = FontLoopParts(labeler or Labeler(), glyphs or Glyphs(), Builder(), comparer,
                                ScriptedCorrector(comparer, corrections), fonts_each_pass)
        book = sample_book()
        return book, run_font_loop(book, Workspace(Path(tempfile.mkdtemp())), parts, 10, 0.002, POLICY, reread)

    def test_stops_when_gain_is_small(self):
        book, report = self.loop([0.80, 0.90, 0.9005], corrections=2)
        self.assertEqual([round(p.mean_match, 4) for p in report.passes], [0.8, 0.9, 0.9005])
        self.assertTrue(report.stopped_because.startswith("match gain"))
        self.assertEqual((book.styles[0].font_id, book.fonts[0].iteration), ("f3", 3))

    def test_fonts_no_part_reads_are_built_once(self):
        labeler = Labeler()
        book, report = self.loop([0.80, 0.90, 0.9005], corrections=2, labeler=labeler, fonts_each_pass=False)
        self.assertEqual((len(report.passes), labeler.seen_fonts), (3, [0, 0, 0]))
        self.assertEqual((book.styles[0].font_id, book.fonts[0].iteration), ("f3", 3))

    def test_stops_when_stable(self):
        _, report = self.loop([0.7], corrections=0)
        self.assertEqual((len(report.passes), report.stopped_because),
                         (1, "stable: no labels, clusters or text changed"))

    def test_cluster_refinement_keeps_the_loop_going_and_sees_the_previous_pass(self):
        glyphs = Glyphs(unsettled=2)
        _, report = self.loop([0.7, 0.8, 0.9], corrections=0, glyphs=glyphs)
        self.assertEqual([p.clusters.moved for p in report.passes], [2, 2, 0])
        self.assertEqual(report.stopped_because, "stable: no labels, clusters or text changed")
        # pass 1 seeds from labels alone; later passes get the previous fonts and line matches
        self.assertEqual([(i, f > 0, m > 0) for i, f, m in glyphs.seen], [(1, False, False), (2, True, True),
                                                                          (3, True, True)])

    def test_moving_cuts_that_improve_nothing_do_not_keep_the_loop_going(self):
        _, report = self.loop([0.7, 0.701], corrections=1, glyphs=Glyphs(unsettled=9))
        self.assertEqual(len(report.passes), 2)
        self.assertTrue(report.stopped_because.startswith("match gain"))

    def test_relabelled_words_are_reread_and_keep_the_loop_going(self):
        moved = [WordRef(0, "l0", 1)]
        labeler, asked = Labeler([moved, moved]), []

        def reread(refs):
            asked.append(refs)
            return len(refs)

        _, report = self.loop([0.8, 0.8, 0.8], corrections=0, labeler=labeler, reread=reread)
        # passes 1 and 2 relabel a word, so neither a zero-gain nor a no-correction pass may stop the loop
        self.assertEqual([p.rescripted for p in report.passes], [1, 1, 0])
        self.assertEqual(report.stopped_because, "stable: no labels, clusters or text changed")
        self.assertEqual(asked, [moved, moved])
        self.assertEqual(labeler.seen_fonts, [0, 1, 1])  # first pass has no fonts; later passes use the last ones


class RecognizeTest(unittest.TestCase):
    def run_stage(self, recognizers):
        page = Page(0, 2400, 3600, 400.0, PageImages("p.png"))
        page.regions = [Region("r0", RegionType.TEXT, Box(200, 300, 2000, 400), reading_order=0)]
        book = Book("b", "s.pdf", "0" * 64, pages=[page])
        env = RunEnvironment(Workspace(Path(tempfile.mkdtemp())), get_profile("local"),
                             Toolkit(recognizers=recognizers))
        out = read_text.__wrapped__(book, env)
        self.assertEqual(book.pages[0].regions[0].lines, [])  # the stage's input is left as it was
        return out.pages[0].regions[0], out

    def test_a_word_the_loop_finds_to_be_fraktur_is_reread_by_a_fraktur_recognizer(self):
        antiqua = FakeRecognizer("antiqua", BackendKind.LOCAL, 0.95)
        fraktur = FakeRecognizer("fraktur", BackendKind.LOCAL, 0.95, scripts=frozenset({"Latf"}),
                                 rereads={"Gotf": "Gott"})
        line = make_line("l0", ["Der", "Gotf", "ist"], 200, 300)
        line.words = [replace(word, script=script) for word, script in zip(line.words, ("Latn", "Latf", "Latn"))]
        region = Region("r0", RegionType.TEXT, line.box, [line], script="Latn")
        router = Router([antiqua, fraktur], get_profile("local"))
        targets = find_misread_words(router, "antiqua", region)
        self.assertEqual(targets, [(0, 1)])
        page, workspace = Page(0, 2400, 3600, 400.0, PageImages("p.png")), Workspace(Path("unused"))
        new_words, changed_count, notes = reread_words(router, page, region, targets, workspace)
        self.assertEqual([(place, w.text, w.script) for place, w in new_words.items()], [((0, 1), "Gott", "Latf")])
        self.assertEqual((changed_count, notes), (1, []))
        self.assertEqual((fraktur.reread_calls, antiqua.reread_calls), ([("Latf", ["Gotf"])], []))

    def test_design_check_word_is_kept_and_flagged(self):
        latin = FakeRecognizer("latin", BackendKind.LOCAL, 0.95, lines=[["see", "Вор", "below"]])
        _, book = self.run_stage([latin])
        self.assertTrue(any("Cyrl (design-check) kept as first read" in f.reason for f in book.flags))

    def test_scripts_come_from_the_text_and_lookalikes_resolve(self):
        multi = FakeRecognizer("multi", BackendKind.LOCAL, 0.95, scripts=frozenset({"Latn", "Cyrl"}),
                               lines=[["from", "M\u043eskva", "to", "Москва"]])
        region, book = self.run_stage([multi])
        words = region.lines[0].words
        self.assertEqual([w.text for w in words], ["from", "Moskva", "to", "Москва"])
        self.assertEqual([w.script for w in words], ["Latn", "Latn", "Latn", "Cyrl"])
        self.assertTrue(any("look-alike" in f.reason for f in book.flags))


class WriterTest(unittest.TestCase):
    def test_alto_marks_word_break_hyphen(self):
        book = sample_book()
        root = convert_page_to_alto(book, book.pages[0]).getroot()
        line = root.find(f".//{ALTO}TextLine")
        tags = [el.tag.removeprefix(ALTO) for el in line]
        self.assertEqual(tags, ["String", "SP", "String", "HYP"])
        self.assertEqual(line.findall(f"{ALTO}String")[1].get("CONTENT"), "wor")
        self.assertEqual(root.find(f".//{ALTO}MeasurementUnit").text, "pixel")

    def test_tex_escape(self):
        self.assertEqual(escape_tex("50% of $5 & #1"), r"50\% of \$5 \& \#1")

    def test_alto_names_the_image_its_positions_refer_to(self):
        page = replace(sample_book().pages[0], images=PageImages(master="pages/0000/master.jpg"))
        cleaned = replace(page, images=replace(page.images, gray="pages/0000/gray.png"))
        names = [convert_page_to_alto(sample_book(), p).getroot().findtext(f".//{ALTO}fileName")
                 for p in (page, cleaned)]
        self.assertEqual(names, ["pages/0000/master.jpg", "pages/0000/gray.png"])

    def test_alto_splits_a_word_at_a_style_change(self):
        book = sample_book()
        word = book.pages[0].regions[0].lines[1].words[0]  # "ld"
        word.style_id, word.language = "roman", "en"
        word.glyphs[1].style_id = "italic"
        line = convert_page_to_alto(book, book.pages[0]).getroot().findall(f".//{ALTO}TextLine")[1]
        tags = [el.tag.removeprefix(ALTO) for el in line]
        self.assertEqual(tags[:3], ["String", "String", "SP"])  # no space inside the word
        first, second = line.findall(f"{ALTO}String")[:2]
        self.assertEqual([(first.get("CONTENT"), first.get("STYLEREFS")),
                          (second.get("CONTENT"), second.get("STYLEREFS"))],
                         [("l", "roman"), ("d", "italic")])
        self.assertEqual(first.get("LANG"), "en")

    def mixed_book(self, fonts_dir: Path) -> Book:
        """A roman line holding an italic word, a Russian word and a Hebrew word.

        Real font files stand in for rebuilt fonts; FreeSerif stands in for a rebuilt Cyrillic face. The
        Hebrew word has no rebuilt font yet, so it is set in the placeholder font.
        """
        book = sample_book()
        for name in ("lmroman10-regular.otf", "lmroman10-italic.otf", "FreeSerif.otf"):
            found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
            shutil.copy(found, fonts_dir / name)
        book.fonts = [Font("roman", "LM Roman", scripts=["Latn"], path="lmroman10-regular.otf"),
                      Font("italic", "LM Roman", "Italic", scripts=["Latn"], path="lmroman10-italic.otf"),
                      Font("cyrillic", "Rebuilt Cyrillic", scripts=["Cyrl"], path="FreeSerif.otf")]
        book.styles = [TextStyle("s-roman", "roman", 11.0), TextStyle("s-italic", "italic", 11.0, italic=True),
                       TextStyle("s-cyr", "cyrillic", 11.0)]
        line = make_line("l9", ["see", "ibid", "and", "Москва", "or", "שָׁלוֹם"], 200, 600)
        for word in line.words:
            word.style_id = "s-roman"
        line.words[1].style_id = "s-italic"
        line.words[3].script, line.words[3].language, line.words[3].style_id = "Cyrl", "ru", "s-cyr"
        line.words[5].script, line.words[5].style_id = "Hebr", None
        book.pages[0].regions[0].lines.append(line)
        return book

    @unittest.skipUnless(shutil.which("kpsewhich"), "TeX Live not installed")
    def test_latex_switches_inside_a_line(self):
        with tempfile.TemporaryDirectory() as d:
            tex = convert_book_to_latex(self.mixed_book(Path(d)), Path(d))
        line = next(l for l in tex.splitlines() if "ibid" in l)
        self.assertIn("{\\cefontB \\fontsize{11.00bp}{13.20bp}\\selectfont ibid}", line)
        # the rebuilt font sits inside \textlang, which would otherwise reset it to the main font
        self.assertIn("\\textlang{russian}{\\cefontC \\fontsize{11.00bp}{13.20bp}\\selectfont Москва}", line)
        self.assertIn("{\\textdir TRT \\textlang{hebrew}{שָׁלוֹם}}", line)
        self.assertIn("\\setotherlanguages{hebrew,russian}", tex)

    @unittest.skipUnless(shutil.which("lualatex"), "lualatex not installed")
    def test_latex_compiles(self):
        with tempfile.TemporaryDirectory() as d:
            tex = Path(d) / "book.tex"
            tex.write_text(convert_book_to_latex(self.mixed_book(Path(d)), Path(d)))
            r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                               cwd=d, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:])
            self.assertTrue((Path(d) / "book.pdf").exists())
            self.assertNotIn("Missing character", (Path(d) / "book.log").read_text(errors="replace"))


    @unittest.skipUnless(shutil.which("lualatex") and shutil.which("pdfinfo"), "lualatex or Poppler missing")
    def test_latex_one_page_per_scan_and_keyword_words(self):
        """Words TeX reads as keywords after glue ("minus", "plus") start lines; no page is added."""
        book = sample_book()
        book.pages[0].regions[0].lines.append(make_line("l7", ["minus", "vobiscum"], 200, 500))
        book.pages[0].regions[0].lines.append(make_line("l8", ["plus", "ultra"], 200, 400))
        second = copy.deepcopy(book.pages[0])
        second.index = 1
        book.pages.append(second)
        with tempfile.TemporaryDirectory() as d:
            tex = Path(d) / "book.tex"
            tex.write_text(convert_book_to_latex(book, Path(d)))
            r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                               cwd=d, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:])
            info = subprocess.run(["pdfinfo", str(Path(d) / "book.pdf")], capture_output=True, text=True).stdout
            self.assertIn("Pages:           2", info)
            first = subprocess.run(["pdftotext", "-f", "1", "-l", "1", str(Path(d) / "book.pdf"), "-"],
                                   capture_output=True, text=True).stdout
            self.assertIn("minus", first.split())  # the scan's first page is the PDF's first page


    def test_latex_one_size_per_block_from_x_height(self):
        """Lines of a block share the size its letters' x-height gives, whatever their box heights; a
        heading with letters enough of another size keeps its own."""
        from cassiodorus.stages.emit.latex_words import XHEIGHT_EM, measure_line_sizes
        from cassiodorus.shared.model import Region, RegionType

        def line(line_id: str, text: str, x_height: int, box_h: int):
            ln = make_line(line_id, [text], 100, 100)
            for g in ln.words[0].glyphs:
                g.box = Box(g.box.x, g.box.y, g.box.w, x_height)
            ln.box = Box(ln.box.x, ln.box.y, ln.box.w, box_h)
            return ln

        body = [line("a", "comes", 20, 60), line("b", "nunc", 20, 30), line("c", "sumus", 20, 140)]
        heading = line("h", "commemoratio", 30, 70)
        sizes = measure_line_sizes(Region("r", RegionType.TEXT, Box(0, 0, 900, 500), body + [heading]), 72.0)
        self.assertAlmostEqual(sizes["a"], 20 / XHEIGHT_EM, places=2)
        self.assertEqual(sizes["a"], sizes["b"])
        self.assertEqual(sizes["b"], sizes["c"])
        self.assertAlmostEqual(sizes["h"], 30 / XHEIGHT_EM, places=2)

    def test_latex_sets_a_block_as_a_box_of_text(self):
        book = sample_book()
        with tempfile.TemporaryDirectory() as d:
            tex = convert_book_to_latex(book, Path(d))
        line = next(l for l in tex.splitlines() if "Hello" in l)
        self.assertRegex(line, r"^(\\cefit\{[\d.]+\}\{)?Hello wor-\}?\\cebr$")
        self.assertEqual(tex.split("\\begin{document}")[1].count("\\cebox{"), 1)


class PipelineTest(unittest.TestCase):
    def run_fake(self, profile: str, recognizers, page_count: int = 1, **settings: str):
        tmp = Path(tempfile.mkdtemp())
        source = write_scans(tmp / "scans", page_count)
        return tmp / "work", run_pipeline(source, tmp / "work", get_profile(profile),
                                          self.choose_tools(recognizers, **settings))

    def choose_tools(self, recognizers, **settings: str) -> Toolkit:
        return Toolkit(layout=[FakeLayout()], recognizers=recognizers, settings=parse_settings(settings))

    def test_full_run_with_fakes(self):
        work, outcomes = self.run_fake("local", [FakeRecognizer("local", BackendKind.LOCAL, 0.95)], page_count=2)
        self.assertEqual([o.status for o in outcomes], ["ran"] * len(STAGES))
        report = json.loads((work / "out/report/report.json").read_text())
        self.assertEqual(report["pages"], 2)
        reasons = {r["reason"] for r in report["fallback_regions"]}
        self.assertIn("script Grek is design-check", reasons)  # Greek falls back in milestone 1
        self.assertTrue((work / "out/images/p0-fig.png").exists())
        ET.parse(work / "out/alto/0000.xml")
        self.assertIn("\\put(", (work / "out/latex/book.tex").read_text())
        self.assertEqual(sorted(folder.name for folder in (work / "stages").iterdir()),
                         [f"{s.number:02d}-{s.name}" for s in STAGES])  # no stage writes under another's number

    def test_second_run_uses_cache(self):
        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        tools = self.choose_tools([recognizer])
        outcomes = run_pipeline(work / "source", work, get_profile("local"), tools)
        self.assertEqual({o.status for o in outcomes}, {"cached"})

    def test_cached_stages_do_not_load_their_books(self):
        """A run where every stage is cached reads no book file: only the hashes of the files."""
        from unittest import mock

        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        tools = self.choose_tools([recognizer])
        with mock.patch("cassiodorus.shared.core.stage_runner.load_book", side_effect=AssertionError("loaded")):
            outcomes = run_pipeline(work / "source", work, get_profile("local"), tools)
        self.assertEqual({o.status for o in outcomes}, {"cached"})

    def test_a_run_resumes_from_a_later_stage(self):
        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        tmp = Path(tempfile.mkdtemp())
        source = write_scans(tmp / "scans")
        tools = self.choose_tools([recognizer])
        first = run_pipeline(source, tmp / "w", get_profile("local"), tools, last_stage=2)
        self.assertEqual([(o.number, o.status) for o in first], [(0, "ran"), (1, "ran"), (2, "ran")])
        later = run_pipeline(source, tmp / "w", get_profile("local"), tools, first_stage=3)
        self.assertEqual([(o.number, o.status) for o in later], [(n, "ran") for n in range(3, len(STAGES))])
        too_late = run_pipeline(source, tmp / "w2", get_profile("local"), tools, first_stage=3)
        self.assertEqual([o.status for o in too_late], ["blocked"])

    def test_a_stage_runs_again_when_a_sidecar_it_reads_changes(self):
        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        workspace, tools = Workspace(work), self.choose_tools([recognizer])
        self.assertEqual(DROP_CAPS.find_path(workspace), work / "stages/04-special_blocks/drop_caps.json")
        write_drop_caps(workspace, [], 3)  # as if misread words had gone with the decoration
        outcomes = run_pipeline(work / "source", work, get_profile("local"), tools)
        self.assertEqual([o.status for o in outcomes[:6]], ["cached"] * 5 + ["ran"])
        self.assertTrue(DOUBTFUL_BLOCKS.find_path(workspace).exists())
        DOUBTFUL_BLOCKS.find_path(workspace).unlink()
        outcomes = run_pipeline(work / "source", work, get_profile("local"), tools, first_stage=4)
        self.assertEqual([(o.number, o.status) for o in outcomes], [(4, "blocked")])
        self.assertIn("needs doubtful_blocks.json of stage 3 first_read", outcomes[0].detail)

    def test_every_sidecar_is_written_by_the_stage_it_names(self):
        written = [(DOUBTFUL_BLOCKS, read_text), (DROP_CAPS, set_special_blocks_apart)]
        for sidecar, writer in written:
            self.assertEqual((sidecar.stage_number, sidecar.stage_name), (writer.number, writer.name))

    def test_stages_leave_their_input_as_it_was(self):
        from cassiodorus.shared.core.stage_runner import RunEnvironment
        from cassiodorus.shared.core.workspace import Workspace
        from cassiodorus.shared.model import convert_book_to_dict, load_book

        work, outcomes = self.run_fake("local", [FakeRecognizer("local", BackendKind.LOCAL, 0.95)])
        tools = self.choose_tools([FakeRecognizer("local", BackendKind.LOCAL, 0.95)])
        env = RunEnvironment(Workspace(work), get_profile("local"), tools)
        for before, stage in zip(STAGES, STAGES[1:]):
            book = load_book(work / "stages" / f"{before.number:02d}-{before.name}" / "book.json")
            snapshot = convert_book_to_dict(book)
            stage.__wrapped__(book, env)
            self.assertEqual(convert_book_to_dict(book), snapshot, stage.name)

    def test_a_code_change_reruns_only_the_stages_it_can_affect(self):
        from unittest import mock

        from cassiodorus.shared.core import stage_runner as run_module

        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        tools = self.choose_tools([recognizer])
        real = run_module.hash_stage_code
        with mock.patch.object(run_module, "hash_stage_code", lambda p,
                               tools=(): real(p, tools) + ("-new" if p == "emit" else "")):
            outcomes = run_pipeline(work / "source", work, get_profile("local"), tools)
        self.assertEqual([o.status for o in outcomes], ["cached"] * (len(STAGES) - 1) + ["ran"])

    def test_a_kept_stage_that_other_code_made_is_named(self):
        """A benchmark on kept stages would not show what has changed in them."""
        from unittest import mock

        from cassiodorus.shared.core import stage_runner as run_module

        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        tools = self.choose_tools([recognizer])
        real = run_module.hash_stage_code
        with mock.patch.object(run_module, "hash_stage_code", lambda p,
                               tools=(): real(p, tools) + ("-new" if p == "layout" else "")):
            outcomes = run_pipeline(work / "source", work, get_profile("local"), tools, first_stage=9)
        self.assertEqual([(o.number, o.status) for o in outcomes], [(2, "outdated"), (9, "cached")])

    def test_a_section_is_known_by_its_stages_old_name(self):
        chosen = parse_settings({"typography.fonts": "0", "recognize.tables": "0", "engine": "kraken"})
        self.assertEqual(chosen.to_dict(), {"font_loop.fonts": "0", "special_blocks.tables": "0",
                                            "first_read.engine": "kraken"})
        self.assertEqual(chosen.get("font_loop.fonts"), "0")

    def test_a_setting_is_known_by_the_stage_that_once_read_it(self):
        chosen = parse_settings({"first_read.decoration": "0", "first_read.second_reader": "none"})
        self.assertEqual(chosen.to_dict(), {"special_blocks.decoration": "0", "complete_read.second_reader": "none"})
        self.assertEqual(chosen.describe(("first_read",)), "")

    def test_settings_by_section_and_by_old_name(self):
        chosen = parse_settings({"tesseract_image": "bilevel", "preprocess.min_rotation": "0.15"})
        self.assertEqual(chosen.get("tesseract.image"), "bilevel")
        self.assertEqual(chosen.get("min_rotation"), "0.15")
        self.assertEqual(chosen.describe(("preprocess",)), "preprocess.min_rotation=0.15")
        with self.assertRaises(ValueError):
            parse_settings({"tesseract.colour": "red"})

    def test_local_profile_blocks_network_inside_stages(self):
        with self.assertRaises(NetworkBlockedError):
            self.run_fake("local", [FakeRecognizer("leaky", BackendKind.LOCAL, 0.95, network=True)])

    def test_cleaning_and_structure_can_be_turned_off(self):
        def list_flags(work: Path, stage_folder: str) -> list[str]:
            book = json.loads((work / "stages" / stage_folder / "book.json").read_text())
            return [flag["reason"] for flag in book["flags"]]

        recognizer = FakeRecognizer("local", BackendKind.LOCAL, 0.95)
        work, _ = self.run_fake("local", [recognizer])
        self.assertTrue((work / "pages/0000/gray.png").exists())
        tools = self.choose_tools([recognizer], **{"structure.enabled": "0"})
        outcomes = run_pipeline(work / "source", work, get_profile("local"), tools)
        self.assertEqual([o.status for o in outcomes[:8]], ["cached"] * 7 + ["ran"])  # no other stage reads it
        self.assertIn("structure skipped (structure.enabled=0)", list_flags(work, "07-structure"))
        work, _ = self.run_fake("local", [recognizer], **{"preprocess.enabled": "0"})
        self.assertFalse((work / "pages/0000/gray.png").exists())
        self.assertIn("preprocessing skipped (preprocess.enabled=0)", list_flags(work, "01-preprocess"))

    def test_a_missing_font_program_blocks_cleanly(self):
        tmp = Path(tempfile.mkdtemp())
        source = write_scans(tmp / "scans")
        parts = FontLoopParts(Labeler(), Glyphs(), Builder(), ScriptedComparer([1.0]), None,
                                programs=("no-such-program",))
        tools = replace(self.choose_tools([FakeRecognizer("local", BackendKind.LOCAL, 0.95)]),
                        font_loop=lambda workers: parts)
        outcomes = run_pipeline(source, tmp / "w", get_profile("local"), tools)
        self.assertEqual((outcomes[-1].status, outcomes[-1].name), ("blocked", "font_loop"))
        self.assertIn("no-such-program", outcomes[-1].detail)


if __name__ == "__main__":
    unittest.main()
