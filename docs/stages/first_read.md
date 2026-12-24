# Stage 3: First read

Printed decoration and tables have pages of their own: [decoration.md](decoration.md), [tables.md](tables.md).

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
may be mostly unknown words. Staves of music read as letters are such lines, and must stay pictures.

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
word is now and then as low ("Thả-đức,", 178 pixels by 2): two letters or more run through that one in the
scan, and it stays. What is as large as a letter and was no word is read again or kept as an image later on (see "Print that nothing holds").

**Second reading** (`first_read/second_reading.py`, on by default when fête is installed; `--set second_reader=none` turns it
off). [Fête](https://zenodo.org/records/24602222) is a transformer that sees the whole page and is asked for the lines
Tesseract found, one after another, by their boxes. It makes 28% fewer errors than Tesseract on the dev books,
but knows no letter's place, sometimes reads another line than it was asked for or goes on into the next one, and stops short of print far off in
the line. So, after the decoration is out of the text:

- its text is taken when it has 0.7 of its letters in common with Tesseract's. Else either fête read another line, or
  Tesseract's reading is useless ("Festa =" for "Festa Januarii.", "xwv" for "xiv"). It is the second when fête is sure
  (0.95), its text has every word of 4 letters or more that Tesseract was sure of, no other line of the page says the
  same, and it is about as long as the ink there (`misread_lines.py`). On 77 pages of the Missale that is 80 of 243 such
  lines, most of them figures in the calendar's tables; the others stay as they were;
- words it adds at a line's end that are the words of the lines beside it go: in a table of contents the page numbers
  are often lines of their own, and would stand there twice. The two readers code accents differently (fête writes "ź"
  as a letter and a sign), so words are compared in one coding;
- like every such model it can get into a loop ("S. 35 u. ff. i. ff. i. ff. u. ff. in" for "S. 35 u. ff. in"). Four words
  or more that it adds in one place, half of them repeats, go when the line has less than half the room they need;
- it sees the whole page and may repeat a line of it over three specks of dirt ("Deus in ætérnum." at the foot of a page of
  the 1888 Breviary). A line whose words have less than a tenth of the usual room for their letters goes: three of 131,900
  lines, none of them print.
- in Fraktur its "=" after a letter is the hyphen, which is printed as two strokes;
- its letters are fitted to Tesseract's: the same letter keeps its box, letters read for others share theirs, and a
  letter Tesseract lost gets the free space beside its neighbours, or a share of theirs. Stage 4 cuts letters anew from
  the ink, so these places need only be near. Where Tesseract lost several letters or a whole word, there is no space
  left between its boxes, and the word was squeezed into a few pixels: then its place is the ink beside them that no
  letter, picture or rule holds (`unread_ink.py`). Beside a vine there is none, for what stands among its leaves and
  Tesseract did not read is in the image of the decoration, and the word was on the page twice. So where two letters or
  more have no place, pieces of the decoration that go on from the line and are as tall as its letters are theirs, and
  leave the image. A single one may be the drop cap's letter. So do pieces that lie in a word whose letters all have
  places: about one letter a page of the Missale was set as text over its own image. A word that was added is kept whole
  in the comparison: "Psal. 71." has the full stop of "Psal." first, or there would be no room for the number;
- blocks that Tesseract was too unsure of, and that would be kept as images, are asked for too (`isolated_unread.py`): page
  numbers between dashes, headings in capitals, short running titles. fête tells print from dirt: a block it reads with
  a mean confidence of 0.9 is text (0.95 for a single letter), and its words are placed at gaps in the ink that are wide and
  leave each word about the width that its letters need. On
  dev that is 62 of 179 such blocks, and all but two say what is printed; ornaments and the edges of leaves stay below
  0.8. A strip that cuts through the letters of another block stays an image, and so does handwriting, which fête reads with
  0.92 confidence: a signature below a decree and an engraver's name under a plate have 0.41 and 0.29 pieces of ink a
  letter, since written letters are joined, and 111 lines of print have 0.53 and up. The line beside such a block gives up the
  words that are now the block's. fête reads one line at a time: of a block of several rows it is asked for each row by
  itself (`stacked_rows.py`), but for rows that another block has already. (Asked for the whole, it read the clearest
  row, which was often the other block's: the line beside a drop cap was lost, and the next one set twice.);
- a word that fête left out stays when it stands two line heights from the rest of its line (the page's number beside a
  running title) and was read with 0.5 confidence. Other words it left out go, and the check for print that nothing
  holds, which runs next, reads their ink again or keeps it.

Books in Vietnamese are left to Tesseract: fête makes four times its errors there (3.9% → 17.1%). It runs in Kraken's
environment as one worker process (`shared/engines/fete_reader.py`, `fete_worker.py`), on a discrete graphics card or an
Apple chip's graphics when there is one (3.4 s a page on a Radeon RX 6900 XT; 9.0 s on an M5, where the processor takes
31.8 s for the same ten dense pages and reads the same text), else on the processor (8 to 9 s a page with 8 threads).
Runs that need
the card at the same time wait for each other. Of the time on 31 pages of 70 lines, 2.2 s each, the page's image takes
0.7 s, finding the lines in it 0.8 s and writing their text 0.6 s; asked for 32 lines at once instead of 128, writing
takes 1.1 s, for the same text, and half precision is no faster on that card. Each line is read by itself, whichever
others are asked for, so its text is kept by its box in `pages/NNNN/fete.json`, for that page image and model: a run that
was stopped goes on where it was, and after a change of layout only the changed lines are read again. Not installed, it is skipped with a flag in the report; a page it fails on keeps
Tesseract's text, with a flag too.

Then words that were read twice go (`double_reads.py`): beside a picture, the areas of letters that are read alone
overlap, and a line that lies in two of them was in the book twice, one over the other. Of two words at one place that
read alike, or of which one is a piece of the other, the one in the longer line stays. In the Missale that is 49 words on
29 pages. Two words at one place that read differently both stay: their boxes may be wrong.
Within a line, a word goes when it is the head or the tail of the one it stands on ("Dómine," and "e,"; "R" and "R.").
So does a line that was read out of the tops of another line's letters: its area was cut too low, and the ascenders, accents
and dots in it read as "aefa" or ". . . r.", which were printed over the line itself. At least 0.3 of its words' area lies in
that line's words, and it is at most 0.3 times as high as the page's usual line, or half its ink belongs to letters
that reach out of it (a sheet number under the last line is as low, but whole). 53 such lines were in the Missale and 7 in
the 1888 Breviary (#26).

**Kraken as second reader** (optional, `second_reader=kraken`): Kraken re-reads every Latin-script line that
Tesseract found, using CATMuS-Print Large for Antiqua and Austrian Newspapers for Fraktur. Where the
two readings differ, the one with more dictionary words wins. The dictionaries (`shared/text/lexicon.py`) are word
lists extracted from Tesseract's own language models. Kraken runs in its own Python environment, one
worker process per model per pipeline worker, and its results go back over a pipe. It skips Polish and
Romanian books, where it made results worse. It is off by default: on dev it gains only 2-3% of the
error rate for about twice the run time.

**GPUs.** Kraken processes run on discrete GPUs only (`shared/core/gpu.py`). ROCm otherwise opens every AMD GPU
it can see, including an integrated one the desktop needs. Each GPU process is started with
`ROCR_VISIBLE_DEVICES` naming only GPUs with at least 2 GB of their own video memory. Without one, Kraken
runs on the CPU. Run training commands (`ketos train`) the same way, with `ROCR_VISIBLE_DEVICES` set.

## Pages that cannot be read (`first_read/unread_pages.py`)

Handwriting is rendered as an image ([fidelity.md](../fidelity.md)). The readers cannot tell it from print, but they fail at it: of a leaf
written by hand most blocks become images for lack of confidence, and a few words between them are guessed. So when both
readers are done, a page with at least half of its text's area unread becomes one image, of the whole page, without its
guessed words, rules and drop caps, and the report says so. Fourteen of the fifteen handwritten leaves bound into the
Missale of 1852 have 77 to 97% unread; of 1,429 benchmark pages none with a word on it has more than 30%, nor any printed
page of the Missale but four leaves that are blank except for stamps and pencil. Such leaves come together, so for a page
beside one 15% is enough: the fifteenth, an index in short lines that pass for words, has 22%. Blocks in a script without
a reader do not count, or a Latin column beside a Greek one would be lost.

Stage 6 cuts such a page from the color scan and keeps only its ink, so that the paper is white and has no stains, torn
edges or writing that shows through from the other side (`crop_assets.py`): what stage 1's black-and-white page has as
ink, and colored ink too faint for that, told from the paper's stains by not being brown. Pale red rubrics that were gone
from the black-and-white page stay this way. Blocks that could not be read on a printed page keep their paper: their
print may be too faint for this. An engraving over a whole page, whose lettering cannot be read either, is
told from writing by its ink: 18 to 25% of the page is black, against 3% of a written one and 15% at most of a page of
dense writing. It keeps its tones: by its ink alone a breviary's frontispiece was bare black strokes.

Still missing: handwritten notes on a printed page that Tesseract reads as text by itself, and pencil too faint for the black-and-white page.

## Print that nothing holds (`first_read/unclaimed_print.py`, on by default)

Recognition drops print without saying so. On 937 dev pages 0.65% of the ink was in no word and no image: 2,552 pieces
of a letter's size on 423 pages. Nearly all of it stood inside a block of text whose lines lacked the words: the first
letter of a word whose box was cut short ("entralprovinzen"), figures in a table's column, page numbers, a line between
two others, a paragraph of a newspaper's advertisements. On 40 pages of the Missale of 1852 it was also the large
ornamented initials, corner flowers and tailpieces that decoration had missed.

After the pages are read and their decoration is known, `shared/model/ink_claims.py` therefore gives every connected piece
of ink to a word whose box covers half of it, to an image, or to the specks (under 0.03 square line heights and shorter
than a line). A piece too tall for a letter that words cover in part is two letters of neighbouring rows that touch, and
theirs, if no more than 0.7 square line heights of it are bare: on every sixth page of the Missale of 1852 there were 78
such pieces, with 0.5 at most, and two initials and ornaments with 1 and more. `claim_leftovers` deals with what is left, and with words that are stretched over far more letters than
they say:

1. Pieces of a letter's size are gathered into stretches of a row. Each is cut out, cleared of other rows' ink and read
   again together with the words beside it (`TesseractRecognizer.read_alone`, one line).
2. Only words read over the unheld letters count. In place of a word that stood there they must say more, keep most of
   its letters and be read with 0.75 confidence; where no word was, 0.75 again (0.9 for a single letter, and 0.5 when
   four letters or more are as many as the pieces printed). They join the line on whose baseline they stand, or make a
   line of their own. The other words of the line stay as they were.
3. A word that says as much as is printed under it and beside it was read right: only its box grows. So does the box of
   a word whose letter broke in two, and the boxes of two words whose letters touch across the rows. A letter that a
   replaced word held and the new one does not goes to the word beside it, if that says as much.
4. Other ink between the text's sides, or beside decoration, is kept as an image of itself, `pNNNN-leftover`, laid over
   the page like the decoration: rules, marks, letters that cannot be read. When an initial touches a letter beside it
   (the N of "IN"), that letter is left out of the image, since its word sets it: the bridge between them, a serif, is
   thin, and the letter stands on its line.
5. Ink over a twentieth of the page or more is a picture wherever it stands. Without a word on it, it becomes a figure
   region cut from the scan; on a leaf without any words, a plate or the cover, that is the whole page, so that the thin
   frame around an engraving and the engraver's name are shown too. Pictures are otherwise only looked for on pages
   with five lines of text. Around words it is a
   frame that runs off the scan, and its ink is kept. The largest piece of real dirt on 784 pages covers 2.1% of its
   page, the smallest such picture 31%.
6. The rest is no print: shadows of the gutter, the scan's edge, stains paler than half of the text's darkness, a
   scanner's watermark. `PageImages.dirt` names a mask of it, so that nothing is dropped without a trace.

On dev: 148 words read, 517 boxes widened, 1,623 pieces kept as images, 1,227 pieces of dirt; 13,360 → 13,237 errors on
the core pages (0.982% → 0.973%), 38 pages better, 9 worse by 1 to 4 errors. On the 18 new books, which it was not tuned
on, 25,505 → 25,441 (5.556% → 5.542%), 22 pages better and 18 worse, most of these because the gold leaves out print
that is now read: page numbers, guide words, line numbers. It takes 0.15 s a page. `--set first_read.leftovers=0` turns
it off. Still open: line numbers that stand close to the text join its lines (Dante's Latin works).

## Daggers (`first_read/daggers.py`)

Neither reader knows the cross that liturgical books print where the priest makes its sign: of the 224 in the 1852
Missale 187 were read as "+", others as "«" or "**". A plus has its bar in the middle, a dagger above it. When at least
three of the book's crosses stand free and two thirds of them have a foot 1.25 times as long as their head, its "+" are
daggers, but for those that stand free and are not, and so is every sign read below 0.6 whose print correlates by 0.76
with their mean. In the Missale 163 of 166 free crosses were daggers and 187 signs changed; in the 52 dev books, the
nine training books and the 18 confirmation books none did. It takes 2 s for the Missale's 825 pages.
