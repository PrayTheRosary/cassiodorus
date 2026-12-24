"""Tests for scoring, gold conversion and page-furniture rules."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from cassiodorus.offline.evaluation.benchmark import adjust_split_word
from cassiodorus.offline.evaluation.scoring import adjust, measure_edit_distance, score_page
from cassiodorus.offline.evaluation.gold_text import (
    convert_html_to_text,
    read_tei_pages,
    build_wikisource_gold,
    convert_wikitext_to_text,
)
from cassiodorus.shared.model import (FURNITURE_REGIONS, Book, Box, Line, Page, PageImages, Region, RegionType, Rule,
                                      Word,
                                       find_enclosing_box)
from cassiodorus.stages.structure.page_furniture import FurnitureRules, mark_furniture
from cassiodorus.stages.structure.reading_order import cut_apart, join_split_lines, order_columns
from cassiodorus.stages.structure.side_notes import place_side_notes
from cassiodorus.offline.training.training_lines import align_lines


def _dp(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class ScoringTest(unittest.TestCase):
    def test_bit_parallel_distance_matches_dynamic_programming(self):
        rng = random.Random(7)
        for _ in range(500):
            a = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 90)))
            b = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 90)))
            self.assertEqual(measure_edit_distance(a, b), _dp(a, b))

    def test_adjust_removes_conventions_not_spelling(self):
        self.assertEqual(adjust("Geſchichte der Ge¬\nmeinde „Ny“ uͤber ﬁnis"), 'Geschichte der Gemeinde"Ny"über finis')
        self.assertEqual(adjust("oui ; « non »"), "oui;«non»")
        self.assertNotEqual(adjust("Thür"), adjust("Tür"))  # spelling still counts

    def test_leaders_do_not_count(self):
        gold = "Vorwort V\nGrauvieh 90\nEnde"
        for ours in ("Vorwort . . . . V\nGrauvieh. . . 90\nEnde", "Vorwort . . .\nV\nGrauvieh . 90\nEnde . . . ."):
            self.assertEqual(adjust(ours).split(), gold.split())
        self.assertEqual(adjust("Und dann ... nichts...\nEr . . . . ging."), "Und dann... nichts... Er.... ging.")

    def test_page_score(self):
        s = score_page("Der Hund bellt.", "Der Hund belt.")
        self.assertEqual((s.errors, s.chars, s.perfect), (1, 15, False))


TEI_SAMPLE = b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>x</fileDesc></teiHeader><text><body>
<pb facs="#f0001" n="1"/><fw place="top" type="pageNum">1</fw>
<p>Erste Zei<choice><sic>l</sic><corr>L</corr></choice>e mit Fu&#223;note<note place="foot" n="*">Die Note.</note> und Ge-<lb/>schichte</p>
<pb facs="#f0002"/><p>Zweite Seite.</p><fw place="bottom" type="catch">Wort</fw>
</body></text></TEI>"""


class GoldTest(unittest.TestCase):
    def test_tei_pages_keep_print_and_move_notes(self):
        pages = read_tei_pages(TEI_SAMPLE)
        self.assertEqual(sorted(pages), [1, 2])
        self.assertEqual(pages[1].body, "Erste Zeile mit Fußnote und Ge-\nschichte\nDie Note.")
        self.assertEqual(pages[1].furniture, "1")
        self.assertEqual((pages[2].body, pages[2].furniture), ("Zweite Seite.", "Wort"))

    def test_tei_pages_say_what_they_leave_out(self):
        pages = read_tei_pages(b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
<pb facs="#f0001"/><p>Die Tabelle gibt an:</p><table><row><cell/></row></table>
<pb facs="#f0002"/><p>Mit <gap reason="illegible" unit="chars" quantity="2"/>en.</p><table><row><cell>1</cell></row></table>
<pb facs="#f0003"/><p>Anzeigen.</p><gap reason="insignificant"/>
</body></text></TEI>""")
        self.assertEqual([pages[n].left_out for n in (1, 2, 3)], ["a table", "", "a passage"])

    def test_names_the_editors_put_over_entries_are_not_print(self):
        pages = read_tei_pages(b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><pb facs="#f0001"/>
<div><head><supplied><persName>Anschel, Julie</persName></supplied></head><lb/><p><hi>Anschel,</hi> Julie, geb. Cappel.</p></div>
<div><head>II. <supplied>T</supplied>eil.</head><p>Gedi<supplied>ch</supplied>te.</p></div></body></text></TEI>""")
        self.assertEqual(pages[1].body, "Anschel, Julie, geb. Cappel.\nII. Teil.\nGedichte.")

    def test_editors_notes_are_not_print(self):
        self.assertEqual(convert_html_to_text('<p>Fig. 1.</p><span class="Annotation">[Nicht gemeinfrei.]</span>'
                                              '<div class="error mw-ext-cite-error">Cite error: no list</div>'),
                         "Fig. 1.")

    def test_html_text_and_furniture_split(self):
        full = ('<div class="prp-page-qualityheader">validated</div><div><p>116</p><p>Hamilton.</p></div>'
                '<p>Erste<br/>Zweite <i>Zeile</i></p>')
        body = "<p>Erste<br/>Zweite <i>Zeile</i></p>"
        self.assertEqual(convert_html_to_text(full), "116\nHamilton.\nErste\nZweite Zeile")
        gold = build_wikisource_gold(full, body)
        self.assertEqual((gold.body, gold.furniture), ("Erste\nZweite Zeile", "116\nHamilton."))

    def test_a_note_ends_where_the_page_turns(self):
        html = ('<p>In Petrarca</p><ol><li><span class="reference-text">erat mihi exiguum <span class="PageNumber">'
                '[<b>422</b>]</span> atque <i>ambiguum</i></span></li><li><span class="reference-text">Ebenda.</span>'
                '</li></ol><p><span class="PageNumber">[423]</span> Text</p>')
        self.assertEqual(convert_html_to_text(html), "In Petrarca\nerat mihi exiguum\nEbenda.\n[423] Text")

    def test_notes_by_the_wiki_s_editors_are_not_print(self):
        notes = ('<ol class="references"><li id="cite&#95;note-1"><span class="reference-text">Siehe S. 3.</span></li>'
                 '</ol>{}<ol class="references"><li id="cite&#95;note-2"><span class="reference-text">Ein Teil des '
                 'Mittelhirns</span></li></ol>')
        heading = '<h2 id="Anmerkungen_(Wikisource)">Anmerkungen (Wikisource)</h2>'
        gold = build_wikisource_gold("<p>Vierter Ventrikel</p>" + notes.format(heading), "<p>Vierter Ventrikel</p>"
                                     + notes.format(""))
        self.assertEqual((gold.body, gold.furniture), ("Vierter Ventrikel\nSiehe S. 3.", ""))

    def test_a_table_that_began_on_an_earlier_page_is_read_as_cells(self):
        body = ('<p>|- |colspan=5 style="text-align:center;"|CHOIR ORGAN'.replace(" |c", "<br>|c") + '<br>|-<br>|14.||'
                'Lieblich Gedeckt|||| 8ft.,||Wood<br>|-<br>|15.||Dolce|| || 8ft.,||Metal</p>')
        full = ("<p>HANDBOOK</p><table><tr><td>CHOIR ORGAN</td></tr><tr><td>14.<br></td><td>Lieblich Gedeckt<br></td><td>"
                "8ft.,<br></td><td>Wood</td></tr></table>")
        gold = build_wikisource_gold(full, body)
        self.assertEqual(gold.body, "CHOIR ORGAN\n14.\nLieblich Gedeckt\n8ft.,\nWood\n15.\nDolce\n8ft.,\nMetal")
        self.assertEqual(gold.furniture, "HANDBOOK")

    def test_printed_strokes_are_no_table(self):
        text = "Rizo en forma de sortija. || Peinado de mujer | a = b |"
        self.assertEqual(build_wikisource_gold(f"<p>{text}</p>", f"<p>{text}</p>").body, text)

    def test_a_passage_transcribed_on_another_wiki_is_left_out(self):
        gold = build_wikisource_gold('<p><span class="iwpage lang-es" lang="es"></span></p><p>Dilecte Fili</p>', None)
        self.assertEqual((gold.body, gold.left_out), ("Dilecte Fili", "a passage in another language"))

    def test_a_footnote_given_at_each_of_its_marks_is_printed_once(self):
        note = '<note place="foot" n="1)">C. F. Mueller, Die Pferdezucht.</note>'
        pages = read_tei_pages(f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
            <pb facs="#f0001"/><p>Die Racen{note}. Das Pferd{note}.</p>
            <pb facs="#f0002"/><p>Der Kopf{note}.</p></body></text></TEI>""".encode())
        self.assertEqual(pages[1].body, "Die Racen. Das Pferd.\nC. F. Mueller, Die Pferdezucht.")
        self.assertEqual(pages[2].body, "Der Kopf.\nC. F. Mueller, Die Pferdezucht.")

    def test_word_split_across_pages_counts_where_printed(self):
        self.assertEqual(adjust_split_word("ging zum Fenster. Unwillkürlich", "ging zum Fenster. Unwill-",
                                           None, "drehte er sich um"), "ging zum Fenster. Unwill-")
        self.assertEqual(adjust_split_word("der Blicke mit", "spräch der Blicke mit", "in ein Zwiegespräch", None),
                         "spräch der Blicke mit")


def _line(i: int, y: int, text: str, x: int = 100) -> Line:
    return Line(f"l{i}", Box(x, y, 40 * len(text), 50), [Word(text, Box(x, y, 40 * len(text), 50))])


class FurnitureTest(unittest.TestCase):
    def test_header_page_number_and_catchword(self):
        body = [_line(i + 1, 300 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
        header = _line(0, 160, "116 Alexander Hamilton.")
        number = _line(11, 300 + 70 * 10 + 60, "[96]", x=800)
        region = Region("r0", RegionType.TEXT, Box(100, 160, 1500, 1500), [header] + body + [number], reading_order=0)
        page = Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region])
        page, moved = mark_furniture(page)
        self.assertEqual(moved, 2)
        types = [(r.type, len(r.lines)) for r in page.regions]
        self.assertEqual(types, [(RegionType.RUNNING_HEADER, 1), (RegionType.TEXT, 10), (RegionType.PAGE_NUMBER, 1)])

    def test_a_page_number_above_a_librarys_label_counts(self):
        body = [_line(i + 1, 300 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
        for label in ("IRIS - LILLIAD - Université Lille, Sciences", "Université Lille"):
            for text, kinds in (("35", [RegionType.PAGE_NUMBER]), ("Lille.", [])):
                lines = [*body, _line(11, 1060, text, x=800), _line(12, 1300, label)]
                region = Region("r0", RegionType.TEXT, Box(100, 300, 1500, 1100), lines, reading_order=0)
                page = Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region])
                self.assertEqual([r.type for r in mark_furniture(page)[0].regions if r.type != RegionType.TEXT], kinds)

    def test_chapter_title_at_top_stays_text(self):
        body = [_line(i + 1, 400 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
        title = _line(0, 160, "Erstes Kapitel")
        region = Region("r0", RegionType.TEXT, Box(100, 160, 1500, 1500), [title] + body, reading_order=0)
        page = Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region])
        self.assertEqual(mark_furniture(page)[1], 0)

    def test_blocks_of_a_column_are_read_from_the_top(self):
        def page(*boxes: Box) -> Page:
            regions = [Region(f"r{i}", RegionType.TEXT, b, [_line(i, b.y, "Zeile", b.x)], reading_order=i)
                       for i, b in enumerate(boxes)]
            return Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=regions)

        def read(*boxes: Box) -> list[Box]:
            return [r.box for r in sorted(order_columns(page(*boxes))[0].regions, key=lambda r: r.reading_order)]
        top, middle, foot = (Box(300, y, 1300, 400) for y in (300, 800, 1300))
        self.assertEqual(read(foot, middle, top), [top, middle, foot])
        self.assertEqual(order_columns(page(top, middle, foot))[1], 0)
        # two columns, with an advertisement under both that layout reads after the first one
        left, right, across = Box(100, 300, 800, 900), Box(1000, 300, 800, 900), Box(100, 1300, 1700, 400)
        self.assertEqual(read(left, across, right), [left, across, right])
        self.assertEqual(read(right, left), [right, left])

    def test_a_block_that_others_stand_between_is_cut_apart(self):
        """The top of a page and a mark at its foot, made one block by layout and read last."""
        def block(i: int, *ys: int) -> Region:
            lines = [_line(10 * i + k, y, f"Zeile {y}") for k, y in enumerate(ys)]
            return Region(f"r{i}", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines,
                          reading_order=i)

        page = Page(0, 2000, 3000, 300.0, PageImages("m.png"),
                    regions=[block(0, 500, 570, 640), block(1, 900, 970), block(2, 200, 270, 2400)])
        after = order_columns(cut_apart(page))[0]
        self.assertEqual([ln.text for r in sorted(after.regions, key=lambda r: r.reading_order) for ln in r.lines],
                         [f"Zeile {y}" for y in (200, 270, 500, 570, 640, 900, 970, 2400)])
        self.assertEqual(len({r.id for r in after.regions}), 4)
        self.assertIs(cut_apart(after), after)
        # a side note stands level with the lines, not between them
        beside = replace(block(1, 545), box=Box(1500, 545, 200, 50))
        page = replace(page, regions=[block(0, 500, 570, 640), beside])
        self.assertIs(cut_apart(page), page)

    def test_a_line_torn_in_two_is_made_whole(self):
        def join(*pieces: Line, first: str = "Un cri se fit", rules: list[Rule] = ()) -> list[list[str]]:
            """A column of five lines, whose third was torn, and the pieces, each a block of its own."""
            texts = ["une ligne entiere de la colonne", "encore une ligne de la colonne", first, "ligne quatre", "fin"]
            column = [_line(i, 500 + 60 * i, t) for i, t in enumerate(texts)]
            blocks = [column, *([piece] for piece in pieces)]
            page = Page(0, 3000, 3000, 300.0, PageImages("m.png"), rules=list(rules), regions=[
                Region(f"r{n}", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines, reading_order=n)
                for n, lines in enumerate(blocks)])
            return [[ln.text for ln in r.lines] for r in join_split_lines(page)[0].regions]

        after = 100 + 40 * len("Un cri se fit") + 40
        self.assertEqual(join(_line(9, 625, "Sans doute, l'un", after))[0][2], "Un cri se fit Sans doute, l'un")
        divider = Rule(after - 20, 400, after - 20, 900, 4)
        self.assertEqual(len(join(_line(9, 625, "Sans doute, l'un", after), rules=[divider])), 2)  # in another column
        self.assertEqual(join(_line(9, 625, "Un", 100), first="cri se fit")[1:], [["Un"]])  # over it, not beside it
        self.assertEqual(len(join(_line(9, 625, "102", after + 300))), 2)  # a table's figure stands farther off
        self.assertEqual(len(join(_line(9, 620, "Note", 1500))), 2)  # outside the column: a side note
        tall = replace(_line(9, 500, "M", after), box=Box(after, 500, 40, 240))  # a smear beside several lines
        self.assertEqual(len(join(tall)), 2)

    def test_a_speck_under_a_header_does_not_hide_it(self):
        body = [_line(i + 1, 300 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]

        def kinds(mark: str, confidence: float) -> list[RegionType]:
            speck = Line("s", Box(700, 230, 40, 30), [Word(mark, Box(700, 230, 40, 30), confidence=confidence)])
            region = Region("r0", RegionType.TEXT, Box(100, 160, 1500, 1500),
                            [_line(0, 160, "116 Alexander Hamilton."), speck] + body, reading_order=0)
            page, _ = mark_furniture(Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region]))
            return [r.type for r in page.regions]
        for mark, confidence in (("©", 0.9), ("==", 0.4), ("Q", 0.3)):
            self.assertEqual(kinds(mark, confidence), [RegionType.RUNNING_HEADER, RegionType.TEXT], mark)
        self.assertEqual(kinds("Q", 0.9), [RegionType.TEXT])  # a letter read well may be a heading

    def test_a_header_is_known_by_its_height_when_its_number_was_misread(self):
        def page(i: int, *tops: tuple[str, int], first: int = 400) -> Page:
            lines = [_line(k, y, text, 100 + 700 * k) for k, (text, y) in enumerate(tops)]
            lines += [_line(10 + k, first + 60 * k, "eine Zeile des Textes, so lang wie alle") for k in range(12)]
            region = Region("b0", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines, reading_order=0)
            return Page(i, 2000, 3000, 300.0, PageImages("m.png"), regions=[region])

        def headers(*pages: Page) -> list[list[str]]:
            book = FurnitureRules().analyze(Book("b", "", "", pages=list(pages)), None)
            return [[ln.text for r in p.regions if r.type in FURNITURE_REGIONS for ln in r.lines] for p in book.pages]

        title = "Aelteste Zeit bis zu den Kreuzzuegen"  # too long to be furniture without its number
        good = [page(i, (f"{70 + i} {title}", 250)) for i in range(1, 5)]
        self.assertEqual(headers(*good, page(5, (f"n {title}", 255)))[4], [f"n {title}"])
        self.assertEqual(headers(*good, page(5, ("Seite", 250), ("der Zeitung", 252)))[4], ["Seite", "der Zeitung"])
        self.assertEqual(headers(page(0, (title, 250)), *good)[0], [])  # a title page, before any header
        self.assertEqual(headers(*good, page(5, (title, 340), first=600))[4], [])  # a chapter opens lower
        self.assertEqual(headers(*good, page(5, (title, 250), first=310))[4], [])  # the text itself, not set off
        self.assertEqual(headers(*good[:2], page(5, (title, 250)))[2], [])  # two pages show no custom
        # the row under a header is text, though a figure stands in it
        close = page(5, (f"74 {title}", 250), first=420)
        close.regions[0].lines[1:1] = [_line(30, 300, "geteilt unter die dazu berechtigten Leute"), _line(31, 302, "3", 1900)]
        self.assertNotIn("geteilt unter die dazu berechtigten Leute", headers(*good, close)[4])

    def test_a_header_read_in_pieces_has_its_number_in_one_of_them(self):
        body = [_line(10 + k, 400 + 60 * k, "eine Zeile des Textes, so lang wie alle") for k in range(12)]
        lines = [_line(0, 250, "Seite 2"), _line(1, 255, "Marburger Zeitung", 700), *body]
        region = Region("b0", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines, reading_order=0)
        self.assertEqual(mark_furniture(Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region]))[1], 2)

    def test_a_short_last_line_is_text_unless_it_is_written_like_a_signature_mark(self):
        def foot(text: str, y: int = 2300) -> str | None:
            lines = [_line(i, 400 + 60 * i, "eine Zeile des Textes, so lang wie die anderen auf der Seite") for i in range(20)]
            region = Region("b0", RegionType.TEXT, Box(100, 400, 800, 2000), [*lines, _line(20, y, text)])
            page, moved = mark_furniture(Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region]))
            return next((r.type for r in page.regions if r.type != RegionType.TEXT), None) if moved else None

        for text in ("beim Rennpferde.", "Breslau 1873.", "Pau d'Arco—1904", "1) S. 403 ff.", "2 Ibid., p. 88",
                     "1) Bacon, novum organum I, 84."):
            self.assertIsNone(foot(text), text)
        for text in ("Krafft, Lehrb. d. Landw. III. 11", "Biblioteka — T 9", "B 2", "20 [305]"):
            self.assertEqual(foot(text), RegionType.SIGNATURE_MARK, text)
        self.assertIsNone(foot("Eigenthum der Bibliothek"))
        self.assertEqual(foot("Eigenthum der Bibliothek", 2950), RegionType.SIGNATURE_MARK)  # a label below the page

    def test_spaced_header_number_stays_with_header(self):
        body = [_line(i + 1, 300 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
        header = Line("h", Box(100, 160, 2300, 50), [Word("12", Box(100, 160, 80, 50)),
                                                     Word("Die", Box(900, 160, 120, 50)),
                                                     Word("Poggenpuhls.", Box(1050, 160, 480, 50))])
        region = Region("r0", RegionType.TEXT, Box(100, 160, 2300, 1000), [header] + body, reading_order=0)
        page = Page(0, 2500, 3000, 300.0, PageImages("m.png"), regions=[region])
        page, _ = mark_furniture(page)
        self.assertEqual([(r.type, r.lines[0].text) for r in page.regions][0], (RegionType.RUNNING_HEADER, "12 Die Poggenpuhls."))

    def test_headers_below_the_top_band_of_a_wide_margined_scan(self):
        def page(top_line: str) -> Page:
            body = [_line(i + 1, 850 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
            region = Region("r0", RegionType.TEXT, Box(100, 700, 2400, 1500), [_line(0, 700, top_line, x=900)] + body,
                            reading_order=0)
            return Page(0, 2500, 5300, 300.0, PageImages("m.png"), regions=[region])
        for text, kind in [("— 100 —", RegionType.PAGE_NUMBER), ("LES PHARES.", RegionType.RUNNING_HEADER),
                           ("Kumen. 197 Laban.", RegionType.RUNNING_HEADER)]:
            p = page(text)
            self.assertEqual(mark_furniture(p)[1], 0)  # 700 is past 12% of 5300
            p = page(text)
            p, moved = mark_furniture(p, top=850, has_capital_headers=True)
            self.assertEqual(moved, 1)
            self.assertEqual(p.regions[0].type, kind)

    def test_margin_line_numbers(self):
        body = [_line(i + 1, 300 + 70 * i, "Dies ist eine ganz normale Zeile Text mit mehr Worten drin") for i in range(10)]
        alone = _line(20, 300 + 70 * 4, "255", x=2500)
        region = Region("r0", RegionType.TEXT, Box(100, 300, 1700, 800), body + [alone], reading_order=0)
        page = Page(0, 2000, 3000, 300.0, PageImages("m.png"), regions=[region])
        page, moved = mark_furniture(page)
        self.assertEqual(moved, 1)
        self.assertEqual([r.type for r in page.regions].count(RegionType.LINE_NUMBER), 1)
        self.assertNotIn("255", " ".join(ln.text for r in page.regions if r.type == RegionType.TEXT for ln in r.lines))

    def _read(self, *regions: list[Line]) -> tuple[list[str], int]:
        """The lines left in the text, and how many were set apart."""
        page = Page(0, 2600, 3000, 300.0, PageImages("m.png"), regions=[
            Region(f"r{n}", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines, reading_order=n)
            for n, lines in enumerate(regions)])
        page, moved = mark_furniture(page)
        return [ln.text for r in page.regions if r.type == RegionType.TEXT for ln in r.lines], moved

    def test_the_page_numbers_of_a_table_of_contents_end_their_rows(self):
        titles = ["Die Entwickelung", "Die Racen des Rindes", "Die Racen", "Grauvieh", "Vieh der Steppen", "Milch"]
        pages = ["84", "88", "89", "90", "90", "121"]
        rows = [_line(i, 500 + 70 * i, t) for i, t in enumerate(titles)]
        numbers = [_line(20 + i, 504 + 70 * i, n, x=1400) for i, n in enumerate(pages)]
        whole = [f"{t} {n}" for t, n in zip(titles, pages)]
        self.assertEqual(self._read(rows, numbers), (whole, 0))
        self.assertEqual(self._read(rows, *([n] for n in reversed(numbers))), (whole, 0))
        one_line = [replace(t, words=t.words + n.words, box=t.box.union(n.box)) for t, n in zip(rows, numbers)]
        self.assertEqual(self._read(one_line), (whole, 0))

    def test_two_columns_of_contents_whose_rows_lie_between_each_other(self):
        columns = []
        for c, (x, y) in enumerate([(100, 500), (1500, 535)]):
            columns.append([_line(100 * c + i, y + 70 * i, f"Titel {c}{i} des Buches", x=x) for i in range(6)])
            columns.append([_line(100 * c + 50 + i, y + 70 * i, str(84 + i // 2), x=x + 1000) for i in range(6)])
        lines, moved = self._read(*columns)
        self.assertEqual(moved, 0)
        self.assertEqual(lines, [f"Titel {c}{i} des Buches {84 + i // 2}" for c in (0, 1) for i in range(6)])

    def test_entries_of_several_lines_have_numbers_that_rise_faster_than_lines(self):
        rows = [_line(i, 500 + 70 * i, "Eine Zeile der Uebersicht") for i in range(13)]
        numbers = [_line(20 + i, 500 + 70 * 3 * i, n, x=1400) for i, n in enumerate(["21", "53", "74", "222"])]
        lines, moved = self._read(rows, numbers)
        self.assertEqual((moved, [ln.split()[-1] for ln in lines[::3]]), (0, ["21", "53", "74", "222", "Uebersicht"]))

    def test_the_columns_of_a_table_stay_in_their_order(self):
        names = ["Lemonade", "Ginger Ale", "Tonic", "Soda Water", "Cider"]
        columns = [[_line(100 + 100 * c + i, 500 + 70 * i, str(n + i), x=x) for i in range(5)]
                   for c, (x, n) in enumerate([(100, 11), (300, 21), (1000, 65), (1300, 45)])]
        rows = [_line(i, 500 + 70 * i, t, x=500) for i, t in enumerate(names)]
        self.assertEqual(self._read(rows, *columns), ([f"{11 + i} {21 + i} {t} {65 + i} {45 + i}"
                                                      for i, t in enumerate(names)], 0))

    def test_a_number_takes_no_row_of_the_table_beside_its_own(self):
        days = [_line(100 + i, 500 + 70 * i, str(n), x=100) for i, n in enumerate([1, 2, 3, 4, 5])]
        rain = [_line(i, 500 + 70 * i, "0.86 mm", x=300) for i in range(4)]  # the fifth was not read
        other = [_line(20 + i, 500 + 70 * i, "Treasure", x=1200) for i in range(5)]
        self.assertEqual(self._read(days, rain, other)[0], ["5", *(f"{d} 0.86 mm" for d in "1234"), *["Treasure"] * 5])

    def test_verse_numbers_count_lines_and_stay_out(self):
        verses = [_line(i, 500 + 70 * i, "Percé jusques au fond du coeur") for i in range(20)]
        for numbers in (["405", "410", "415", "420"], ["540", "545", "55", "555"]):  # the second has a misread one
            margin = [_line(30 + i, 500 + 70 * 5 * i, n, x=1500) for i, n in enumerate(numbers)]
            self.assertEqual(self._read(verses, margin), ([v.text for v in verses], 4))


class WikitextTest(unittest.TestCase):
    def test_page_body(self):
        wikitext = ("<noinclude>{{rh|388|''THE MONTHLY.''|}}</noinclude>{{hwe|vices|devices}}, to be "
                    "[[w:x|hereafter]] spoken of, by 0<sup>s</sup>.2<ref>note</ref> {{sc|Smith}} and "
                    "{{c|{{larger|TITLE}}}}<br />next<noinclude>{{smallrefs}}</noinclude>")
        self.assertEqual(convert_wikitext_to_text(wikitext),
                         "vices, to be hereafter spoken of, by 0s.2 SMITH and TITLE\nnext")


class LineAlignmentTest(unittest.TestCase):
    @staticmethod
    def _lines(*texts):
        return [Line(f"l{i}", Box(0, i * 10, 100, 10), [Word(t, Box(0, 0, 1, 1))]) for i, t in enumerate(texts)]

    def test_gold_with_line_breaks(self):
        gold = "Erste Zeile hier\nzweite Zei¬\nle mit Fehler\ndritte Zeile."
        pairs = align_lines(self._lines("Erste Zeile hier", "zweite Zei-", "le rnit Fehler", "dritte Zeile,"), gold)
        self.assertEqual([p.gold for p in pairs][:2], ["Erste Zeile hier", "zweite Zei-"])
        self.assertIn("dritte Zeile.", [p.gold for p in pairs])

    def test_gold_in_paragraphs_drops_hyphenated_lines(self):
        gold = "Erste Zeile hier zweite Zeile mit Fehler und ein Zimmer dritte Zeile."
        lines = self._lines("Erste Zeile hier", "zweite Zeile rnit Fehler", "und ein Zim-", "mer dritte Zeile.")
        self.assertEqual([p.gold for p in align_lines(lines, gold, by_lines=False)],
                         ["Erste Zeile hier", "zweite Zeile mit Fehler"])


class SmallCapsTest(unittest.TestCase):
    def test_capitals_and_mixed_case_match(self):
        self.assertEqual(score_page("Knowles Not lurid. Agatha", "KNOWLES Not lurid. AGATHA").errors, 0)
        self.assertEqual(score_page("FOSCOLO scrisse", "Foscolo scrisse").errors, 0)

    def test_other_case_errors_still_count(self):
        self.assertEqual(score_page("Knowles came", "knowles came").errors, 1)
        self.assertGreater(score_page("Knowles", "KNOWLES").strict_errors, 0)


class RomanianCommaTest(unittest.TestCase):
    def test_cedilla_and_comma_below_score_equal(self):
        self.assertEqual(score_page("Știință și țară", "Ştiinţă şi ţară").errors, 0)


class LettersTest(unittest.TestCase):
    def test_vietnamese_verse_by_its_letters(self):
        from cassiodorus.shared.text.language_identification import identify_language
        verse = "Thiếu chi thợ ở trên nhì, Gáe lò đường phối ở tà mé sông. Chảo lò thợ sắm sáng dùng."
        self.assertEqual(identify_language(verse).languages, ("vi",))
        self.assertEqual(identify_language("Pater Thisbēs. Hem! Venī mēcum, filia mea.").languages, ())


def _block(name: str, order: int, x: int, y: int, w: int, texts: list[str]) -> Region:
    lines = [Line(f"{name}-{i}", Box(x, y + 60 * i, w, 50), [Word(t, Box(x, y + 60 * i, w, 50))])
             for i, t in enumerate(texts)]
    return Region(name, RegionType.TEXT, Box(x, y, w, 60 * len(texts)), lines, reading_order=order)


class SideNoteTest(unittest.TestCase):
    def _order(self, *regions: Region) -> list[tuple[str, str]]:
        page, _ = place_side_notes(Page(0, 2400, 3000, 300.0, PageImages("m.png"), regions=list(regions)))
        return [(r.id, r.type.value) for r in sorted(page.regions, key=lambda r: r.reading_order)]

    def test_each_note_is_read_before_the_paragraph_it_stands_beside(self):
        first, second = _block("a", 0, 200, 300, 1500, ["Articolo"] * 8), _block("b", 1, 200, 900, 1500, ["La strada"] * 9)
        order = self._order(first, second, _block("n1", 2, 1760, 310, 300, ["Durata", "della"]),
                            _block("n2", 3, 1760, 905, 300, ["Garanzia"]))
        self.assertEqual(order, [("n1", "marginalia"), ("a", "text"), ("n2", "marginalia"), ("b", "text")])

    def test_a_block_is_cut_at_the_paragraph_a_note_stands_beside(self):
        articles = _block("a", 0, 200, 300, 1500, ["Art. 16. Tanto i frutti", "due rate", "Art. 17. La Società",
                                                   "nè sugli", "Art. 18. Le azioni", "quindi tutti"])
        for line in articles.lines[::2]:
            line.box = replace(line.box, x=280, w=1420)
        height = articles.lines[1].box.y - articles.lines[0].box.y
        notes = [_block(f"n{i}", i + 1, 1760, 300 + 2 * i * height, 300, ["Pagamenti"]) for i in range(3)]
        page, _ = place_side_notes(Page(0, 2400, 3000, 300.0, PageImages("m.png"), regions=[articles, *notes]))
        read = [(r.type.value, [ln.text[:7] for ln in r.lines]) for r in sorted(page.regions,
                                                                                key=lambda r: r.reading_order)]
        note = ("marginalia", ["Pagamen"])
        self.assertEqual(read, [note, ("text", ["Art. 16", "due rat"]), note, ("text", ["Art. 17", "nè sugl"]),
                                note, ("text", ["Art. 18", "quindi "])])
        self.assertEqual(len({r.id for r in page.regions}), len(page.regions))

    def test_an_indented_list_does_not_hide_where_paragraphs_begin(self):
        articles = _block("a", 0, 200, 300, 1500, ["Art. 20. Il Comitato", "resta in carica", *["Paolo Lampronti."] * 5,
                                                   "Art. 21. In caso di", "Membri che lo"])
        for i in (0, *range(2, 8)):
            articles.lines[i].box = replace(articles.lines[i].box, x=280 if i in (0, 7) else 500)
        note = _block("n", 1, 1760, articles.lines[7].box.y, 300, ["Elezione"])
        page, _ = place_side_notes(Page(0, 2400, 3000, 300.0, PageImages("m.png"), regions=[articles, note]))
        read = [r.lines[0].text[:8] for r in sorted(page.regions, key=lambda r: r.reading_order)]
        self.assertEqual(read, ["Art. 20.", "Elezione", "Art. 21."])

    def test_columns_headings_and_numbers_stay(self):
        columns = [_block("a", 0, 200, 300, 900, ["links"] * 9), _block("b", 1, 1200, 300, 900, ["rechts"] * 9)]
        self.assertEqual([i for i, _ in self._order(*columns)], ["a", "b"])
        page = [_block("h", 0, 800, 200, 300, ["Titel"]), _block("a", 1, 200, 300, 1500, ["Text und Text"] * 9),
                _block("v", 2, 1760, 500, 60, ["15"]), _block("t", 3, 1712, 700, 200, ["torn off"])]
        self.assertEqual(self._order(*page), [("h", "text"), ("a", "text"), ("v", "text"), ("t", "text")])


if __name__ == "__main__":
    unittest.main()


class ModelAlphabetTest(unittest.TestCase):
    def test_letters_the_book_uses_and_the_model_lacks(self):
        from cassiodorus.shared.engines.tesseract_models import find_missing_letters

        text = "Ecclesiæ quǽsumus ætérnæ glóriam " * 20 + "þ"  # þ: once, noise
        lacking = find_missing_letters(text, frozenset("abcdefghijklmnopqrstuvwxyzEéóǽ"))
        self.assertEqual(lacking, ["æ"])
        ornament = "Dizionario aereo italiano Ø " * 20  # a symbol read as a letter, standing alone
        self.assertEqual(find_missing_letters(ornament, frozenset("abcdefghijklmnopqrstuvwxyzD")), [])

    def test_a_language_model_without_the_books_letters_is_dropped(self):
        import shutil
        from pathlib import Path

        from cassiodorus.shared.engines.tesseract_models import SYSTEM_TESSDATA_FOLDER, drop_incomplete_models

        if shutil.which("combine_tessdata") is None or not (SYSTEM_TESSDATA_FOLDER / "lat.traineddata").exists():
            self.skipTest("Tesseract's lat model or combine_tessdata missing")
        latin = "Contra persecutores Ecclesiæ. Quæsumus, Dómine. Allelúja, allelúja. " * 10
        model, notes = drop_incomplete_models("lat+Latin", latin)
        self.assertEqual(model, "Latin")
        self.assertIn("æ", notes[0])
        self.assertEqual(drop_incomplete_models("lat+Latin", "Dominus vobiscum. " * 10)[0], "lat+Latin")


class DecisionsTest(unittest.TestCase):
    def test_a_recognizer_reads_with_the_books_decisions(self):
        """The probe's choices travel in the book: a reader bound to them uses the book's model."""
        from cassiodorus.shared.engines.engine_interfaces import bind_to_book
        from cassiodorus.shared.engines.tesseract_reader import TesseractConfig, TesseractRecognizer
        from cassiodorus.shared.model import Decisions

        recognizer = TesseractRecognizer(TesseractConfig(), "Latf")
        self.assertEqual(recognizer.model, "Fraktur")
        bound = bind_to_book(recognizer, Decisions("Latf", ["de"], {"Latf": "Fraktur_ce4+frk"}, [3, 4], {"Fraktur": 0.2}))
        self.assertEqual((bound.model, recognizer.model), ("Fraktur_ce4+frk", "Fraktur"))
        self.assertEqual(bind_to_book(recognizer, None).model, "Fraktur")
