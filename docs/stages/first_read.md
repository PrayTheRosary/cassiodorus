# Stage 3: First read

Tesseract's text of every region. What it does not settle is left to the next two stages: decoration and tables
([decoration.md](decoration.md), [tables.md](tables.md)), and what is still unread then ([complete_read.md](complete_read.md)).

For each region, the router (`stages/first_read/reader_routing.py`) asks the recognizers its profile allows (today only
local ones), and the next one only while the best confidence is under the profile's retry threshold. A region whose best reading stays under the keep-as-image threshold (0.6) is not
transcribed: it is cropped as an image and flagged. Regions in a script the pipeline does not yet
fully support are treated the same way.

Recognizers are unsure of good print too, above all of headings and rubrics in a type they were not trained on. So
once all pages are read, a region with a confidence of 0.45 or more becomes text after all when at least 80% of
its letters stand in words that its languages' word lists or the rest of the book know (`stages/first_read/doubtful_blocks.py`).
On dev 9% of the letters in such regions are wrong, against 29% in all regions between 0.45 and 0.6. Reading them
again alone, or with Tesseract's stock models, did not help. From 20 letters on, 65% is enough, because speckled print
spoils some words of every paragraph and chance finds matter less; but then no more than a tenth of the region's lines
may be mostly unknown words. Staves of music read as letters are such lines, and must stay pictures. What was read of the
regions that stay pictures is kept beside the book (`doubtful_blocks.json`): it shows stage 4 where a table is, and helps
stage 5's second reader.

Tesseract's hOCR output gives every word its glyph boxes and confidences. In about 3 words of 1,000 the last
letter's box runs on over the words after it, so it is cut where the next word begins. Because every word carries
its own script, a script change can happen mid-line (`stages/first_read/script_boundaries.py`):

1. Each word gets a first script estimate from its recognized letters, taking into account letters
   that look alike across scripts (Latin o and Greek ο, for example).
2. Words labelled with a script their recognizer does not read are read again from a crop by one
   that does.

The estimate comes from the letters alone, so a Cyrillic word that a Latin-only model read as Latin
letters is not caught here; the font loop is meant to catch it, since it will match no Latin
font well.

**Specks of dirt** that were read as text go before decoration is looked for (`read_dirt.py`): lines of one word that is
less than 0.22 line heights high and 0.6 wide, and marks alone that are less than 0.12 both ways, smaller than a full
stop. A speck of five pixels stood as a large "A" at the foot of a page. The smallest letters and figures that stand
alone are the raised figures of sheet marks ("e²"), 0.27 line heights high. In the finished text of the 1888 Breviary
that was 12 lines, in the Missale 34 and in the dev books 2; on the scans none of the 48 is a word or a mark of its own.
Marks that small also go at both ends of a line, where one kept a drop cap from being the line's. Full stops stay there,
and every mark inside a line: they are the dots of leaders. Letters and tall marks ("|") lower than 0.1 line heights
are scraps of a rule, however wide ("iail", 204 pixels by 4), and go in the same places. Tesseract's box for a printed
word is now and then as low ("Thả-đức,", 178 pixels by 2): two letters or more run through that one in the scan, and it
stays. What is as large as a letter and was no word is read again or kept as an image later on
([complete_read.md](complete_read.md), "Print that nothing holds").
