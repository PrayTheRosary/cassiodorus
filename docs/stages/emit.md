# Stage 9: Emit

- **ALTO 4** (`stages/emit/alto_xml.py`): one XML file per page with regions, lines, words, glyphs, confidences
  and the processing record. ALTO keeps color with the font (`FONTCOLOR`), so a style has one entry per ink.
  The image it names is the cleaned page (`pages/NNNN/gray.png`), which its positions refer to.
- **LuaLaTeX** (`stages/emit/latex_page.py`): one PDF page per scanned page at the same size. The rebuilt fonts carry the
  book's letters with their spacing, kerning and ligatures, so LaTeX sets the text as the printer did, and the `.tex` file
  can be read and corrected: no letter, word or line is placed by hand.

  **Blocks of text** (`stages/emit/latex_blocks.py`). A column of lines is one box (`\cebox`) with its measured place and width,
  its type size and its leading. In it stands plain text with the book's line breaks (`\cebr`), and TeX justifies the
  lines. How a line stands between the edges that several of the column's lines share says what it is: justified, the last
  of a paragraph, indented (`\ceindent`), beside a drop cap or a picture (`\cehang`, `\cedrop`), centered, set right. Lines
  that begin and end at the same places beside a picture are a justified block, not lines set right; a line centered beside
  one is centered in the room that is left. Where most lines of a column share their middle but not their edges, as on a
  title page, all of them are centered and the widest tells the box. Each size of type in a column has its own leading. A line more than a fifth of
  the leading off its place begins a paragraph, unless the next line is back in place and it was only measured a little
  off; `\vskip` makes up what the leading does not. A title over two columns has a box of its own, as wide as it is: in the
  first column's box it was squeezed to half its width. A line that fits two columns equally well, as a heading of the
  second does when the first begins with such a title, goes to the one whose last line it stands under. A gap after a sentence is a double space where the printer made it one (`\cegap`: it stretches with the line's
  other spaces), one three times as wide as the others an `\hfill`
  ("Introitus.     Ps. 33."); in lines that are not justified, words stand as far
  apart as in the book (verse is often set wide). A heading whose words stand evenly, but 0.1 em or more farther apart or
  closer than its column's, has a word space of its own (`\spaceskip`): what its letters leave of the line's width. Where
  that is more than 1.5 times the gaps seen between its words, the line ends in dirt, and the gaps count instead. Clearly
  wider gaps are kept (`\hspace`), so that the syllables of a
  chant stand under their notes. Words printed with their letters apart are letterspaced in their font (below),
  capitals in a narrower or wider cut (less than 0.85 or more than 1.2 times the width) are scaled. Which of the two a wide
  line is, its letters' places tell: a wide cut widens an M more than an I, spacing adds the same to both. Of 112 lines of
  the 1852 Missale that were scaled wider, 97 are spaced or as wide as their font. Letters count as set apart
  when at least three quarters of a word's (or a whole line's) steps agree to within 0.06 em, or 0.4 of the spacing,
  and the spacing is no more than 0.8 em: the gaps between syllables under chant ("fi dé li um"), a word measured from
  inside a drop cap, or a piece of frame read as letters had been spread over every letter of a word. A word of five
  letters or more also counts when fewer than a quarter of its steps are the font's own and none is more than 0.5 em too
  wide: a heading's font cast from spaced and from ordinary print has the spacing in the width of some letters
  ("S a b b a t o" in the Breviary measures 0.12 to 0.48). Punctuation does not tell, since a period stands close even to
  a spaced word (as in German emphasis, "e n d e m i s c h."); a word of two letters is spaced as the word beside it when
  it agrees with it. Lines in capitals, whose widths differ much, need not be even. Against the gaps between the letters'
  ink, in ten books, 374 of 1,574 spaced words are more than 0.06 em off instead of 402, and 240 of 25,810 ordinary ones
  instead of 491; in 18 books that were not used to choose the rule 162 instead of 158, and 222 instead of 255.
  A line that would not
  fit even with narrow spaces is scaled to its width (`\cefit`), as is all text in a font that was not rebuilt.

  *The type's size* comes from how far the letters of its words stand from each other, compared with the font: on 115
  pages of the 1852 Missale the height of the letters gave 10.1 to 10.5 pt for lines of one type, their distances a steady
  10.3, and with that size letters stand a third nearer to their print within a word (0.22 pt in the middle, 0.31 before).
  Spacing every pair of letters anew gained almost nothing more. Lines within 6% of one size are of one type, which is the
  same in the whole book; a page that was photographed from nearer or farther is scaled as a whole (five of 12 pages of
  one dev book by about 4%). Where the words do not tell, the size comes from the ink height of x-height letters (a, c, e, m,
  n, o, ...): one per block, the median of its lines, and a line keeps its own only where enough letters show one that
  clearly differs. A line in capitals has none; from five letters on it is measured by its font's capitals.

  *How near this comes to the print:* over 45 dev books (12 pages each) half the words stand within 0.8 pt of their print
  sideways, and in the middle book 98% within 5 pt. Setting every letter at its measured place
  came nearer pixel for pixel, but lines wobbled, readers of the PDF found torn words, and nobody could edit the `.tex`.

  **The baseline** (`shared/model/line_measures.py`) of a line, which its box and the font builder use, is where the letters
  stand: a line fitted through the feet of the line's flat-footed letters (i, k, l, m, n, r, u), since Tesseract's baseline
  sits up to 6 px below the ink and tilts by up to ±5 px end to end, differently on every line. Only feet that most of the
  line's letters agree on count: a letter cut with ink of the line below tipped the whole line ("passióne, nobis
  profíciant" in the Missale). A slope that is neither level nor Tesseract's has to hold 8 more letters for each x-height
  by which it tips the line's ends. Where a line has 10 feet or more over most of its width and a quadratic fits them
  clearly better than a straight line (F > 10), the baseline is that curve: a page that curls into the gutter bends its
  lines. 96 of 222 English dev lines curve (by 3 px in the middle, median), 137 of 471 French, 8 of 163 Fraktur. In print
  they were straight, and so they are set.

  **Fonts and languages** (`stages/emit/latex_words.py`). Font, size, language, direction and ink switch wherever a word or part
  of a word does: directions use LuaTeX's `\textdir`, languages use polyglossia. French is declared with polyglossia's
  `autospacing` and `autospaceguillemets` off: it put a space of its own before ; : ! ?. Words are set in the font stage 6
  rebuilt for their style (words without one take the body style's when its script matches); a letter the font lacks, with
  its accents, is switched to FreeSerif (Italic, Bold). LuaLaTeX loads the current font afresh at every new size, and
  FreeSerif takes 10 MB each time, so each box names its rebuilt font before its size, and no font carries a fallback of
  its own: the whole Missale had passed 15 GB at page 400. Otherwise text is set in FreeSerif, which stays the main font
  either way, since polyglossia checks that it covers every script the book's languages use.

  **The text in the PDF** (`stages/emit/latex_fonts.py`). XReader, Evince and other readers built on poppler do not use
  the order in which a PDF holds its text: they work out words, lines and columns from the letters' places, their
  advances and the font's size. Text given beside the letters (ActualText) does not help: a selected word that has
  it is painted as an empty box. Poppler takes words less than 0.7 to 1 font sizes apart for neighbours in a column, and
  lines up to 1.5 font sizes apart. The Missale's columns stand 0.5 apart and its lines 1.0, so its fonts in
  `out/latex/fonts/` get two thirds of their true size as their nominal one, with glyphs half again as large (`Scale` in
  the `.tex` file, whose sizes stay true). What is still missing between the columns is the paper beside the first and the
  last letter of each line: in such a book these have forms that leave it out, which a few lines of Lua (`margins.lua`)
  put there when TeX has broken the lines. The letters stand where they stood. A letter printed in its font's second shape
  (`Glyph.variant`, a small capital) has a character that the PDF gives as the letter it is.

  Each printed font is one `.otf` file ([fidelity.md](../fidelity.md)). Letterspaced type is that same file, loaded with
  every letter so much wider: a few lines of Lua (`letterspacing.lua`) add a font feature for it, `cespacing=0.12` for
  0.12 em. LaTeX's own `LetterSpace` puts gaps between the letters instead, and readers built on poppler part a word at
  gaps of 0.1 em: "d o m i n o r u m" was nine words to copy or search. LuaTeX embeds a font once for each full name, with
  the letter widths of its first use, so each spacing has a full name of its own. The Missale had 103 widened copies of
  its fonts before.

  The document names its images and fonts from its own folder, so `out/` can be moved or sent whole.
  Figures and image fallbacks are placed at their boxes, and rules are drawn as lines under them, in their ink. Each
  page's picture sits in a box of no height, so TeX never breaks a page itself and the PDF has exactly one page per
  scan. The `.tex` file is written but not compiled by the pipeline: `cassiodorus typeset WORKDIR` does that, or `lualatex book.tex` (not
  `luatex`, which is plain TeX without LaTeX).
- **Tables** (`stages/emit/latex_tables.py`) are LaTeX tables (`tabular`, with the `array` package) of the printed size:
  every column has its measured width and every row its measured height, so an entry can be corrected, added or taken
  out without moving the rest. In its cell an entry stands at its measured place, set like any line; a heading over
  several columns is a `\multicolumn`, one printed sideways is turned. The rules that run along the table's rows and
  columns are the table's, at their measured place, length and thickness and in their ink, and take no room; the page
  draws the others. The commands for this (`\ceat`, `\cerow`, `\celevel`, column types `E` and `U`) are explained at the
  top of the module and are in the preamble only of books with tables. The contents of each table are also written as
  data (`stages/emit/table_csv.py`): `out/tables/p0012-table0.csv` has a row for each row, as printed, without leaders.
- **Plain text** (`stages/emit/plain_text.py`): `out/text/book.txt`, the words in reading order without their places: one
  printed line per line, a blank line between regions, a form feed between pages. Page furniture and regions kept as
  images are left out. Printed line breaks stay, since line ends are not analyzed yet.
- **Quality report** (`stages/emit/quality_report.py`): every flag raised along the way, per page and region.
- **Ink check** (`stages/emit/ink_check.py`): the last step. It gives every piece of the ink of the black-and-white page
  images to the finished book's words, to its image files (which it opens: an image that was never cut holds nothing),
  to the drop caps that have a font, to the drawn rules, to the dirt stage 5 set aside, or to the specks. What is left is missing from the
  book. The report's `ink` section says whether the book is `complete`, the shares of the ink, and per page how many
  pieces are missing and where the largest stand (where an image shows a piece only in part, the rest counts as one: a
  rule that touched the frame of a page was once lost unseen); `crowded_words` lists words over far more print than they say, whose
  text is doubtful though their ink is held. When ink is missing, `cassiodorus run` says on which pages and ends with
  exit code 3. The check sees the page as stage 1 left it, so it cannot tell when the clean-up there took print away,
  and it does not judge whether words were read right.

## Corrections: rules (`stages/emit/rule_corrections.py`)

Up to here the book model says where things stand on the scan. The LaTeX is
made from a copy in which small faults of the press and the scan are mended, as the [fidelity rules](../fidelity.md) ask. So far these are
the printed rules. Each is measured again in the gray image, by the darkness across it: in the black-and-white one a
hairline is two or three pixels thick, and the frame of the 1852 Missale came out twice as heavy as printed. Rules that ran
together there become two again, pieces of a worn rule are joined, those within 1.5° of level or upright are made so,
corners are closed, the two halves of a double rule end together, and thicknesses that lie close together are made one.
Of the Missale's 19,201 rules 10,667 were off level by more than 0.25 pt, by 5 pt at most, and none is now; the usual
thickness goes from 0.62 to 0.32 pt; and ends of double rules lie more than half a point apart in 13% instead of 72%.
It takes 15 s for 825 pages. ALTO and the check of the ink keep the scan's places. The report's `corrections` section
(`stages/emit/correction_summary.py`) lists the rules that were farthest out of level and the pages that moved farthest, the
largest first, so that a wrong correction shows.

## Corrections: edges and lines of text (`stages/emit/latex_blocks.py`)

A column's leading is the middle of many pairs of lines far from each
other, and its place is fitted to all its lines, not to the first alone. Columns above each other whose edges differ by less
than 0.2 em share those of the longest. So does a column with a line that reaches such an edge: in a block of three lines
the two short ones may end at one place by chance, and the full line was squeezed into their width. Lines of columns side by
side are not brought to one level: they miss it by 0.3 pt in the middle, as far as can be told in the print too.

## Corrections: page size and margins (`stages/emit/page_margins.py`)

Pages lie a little differently on their scans and are cut to slightly
different sizes. In the finished book every page has the book's usual size (a folded plate or a cover that differs by more
than 8% keeps its own), and all that is on a page moves together to where print usually stands on that side of the book. The
page's rules, the edges its lines share, its running header, its first and its last line vote on the step; pages with nothing
in common with the others move as their neighbors do. Nothing changes its place against the rest of its page. Judged by
things that took no part in the vote, the usual distance from the middle falls from 2.6 to 1.0 pt at the right edge of the
text (62 book sides of the dev books), from 1.8 to 0.5 pt at the running header (37), and in the Missale from 2.9 to 0.3 pt
at the outer rules of the frame. The Missale's frames are not all equally high (540 to 552 pt), so their heads line up and
their feet do not.

## Finished pages (`stages/emit/finished_pages.py`, `cassiodorus typeset WORKDIR`)

The ink check asks whether the book model
holds all ink; it cannot see what LaTeX makes of that. `cassiodorus typeset` makes `book.pdf` and lays every page on its scan,
the scan moved as the page was for its margins. What has no counterpart within 2.4 pt is *displaced* when the same print stands
up to 14 pt aside or 9 pt above or below, else *missing* from the page or *added* to it; dirt and pieces smaller than half a
letter of a heading do not count. `out/report/finished-pages.json` lists the pages by kind, the worst first, with boxes in
points; it counts them from 0, as all reports do, while the terminal names pages of the PDF, from 1. It takes about a minute for 825 pages, after LuaLaTeX's six. The exit code is 3 when print is missing.
