# Stage 4: Printed decoration and drop caps

Code: `special_blocks/ornaments.py`, `special_blocks/find_dividers.py`, `special_blocks/rule_measurement.py`, `special_blocks/page_decoration.py`,
`special_blocks/find_initials.py`.

Tesseract's layout sees only text. On a decorated page (a missal's frames, a chapter's initial) it
reads a frame's edges as "|", "I" or "`", an ornament as a block it cannot read, and a drop cap as a
tall letter, often the wrong one, sometimes swallowing the word beside it ("Ratres:" read with the F
as one "P"). So the first step of stage 4 (on by default; `--set decoration=0` turns it off) looks for
decoration in each page's ink, in units of the page's line height (the book's, on pages with fewer
than 10 lines; pages with fewer than 5 are skipped):

- **Rules**: long straight strokes, found by morphological opening with long thin kernels (at least
  12% of the page and 6 line heights long, at most 0.6 line heights or 1/80 of their length thick). Each is then measured
  (`rule_measurement.py`): its ends, slope and thickness, step by step along its length. A plain straight one becomes a `Rule` of
  the page, which is drawn as a line; breaks are mended, a worn end is followed as far as it goes, and a double rule makes
  two, also where ink fills up to 45% of the gap between its lines, unless they run together: that is an ornament that
  tapers. One that swells, waves or has ornaments strung on it is no plain line and stays in the image, and so do the
  strokes of a drawing (but not those inside a frame that runs around the page's text) and shadows: an upright stroke to one side of all text that leans by more than 1.2%, or meets no
  other rule and has no counterpart on the other side. Of 1,581 strokes inside the pages of 40 dev books and 40 pages of
  the Missale, 1,455 are drawn; the rest looked at are drawings, dark bars and shadows, and a few rules.
  Where the page bent its print, a strip of a rule lies beside the straight line that is drawn for it. It is the rule's
  own ink and no ornament when it is a line height long or more, reaches no farther out than 1.5 times the rule's
  thickness, touches it over half its length, and does not go on past its end, where a frame's rounded corners begin.
- **Blobs**: what remains, in connected pieces at least 1.7 line heights tall (or 4 wide), leaving
  out thin slivers along the rules and pieces mostly inside words read with confidence 0.6 or more.
- **Drop caps**: blobs of a letter's proportions, 1.7 to 9 line heights tall, with two or more rows
  of ink just right of them (found from the ink, since the first word is often lost), the first level
  with the cap's top, a line just above or below starting where the cap does, and no text to the left
  unless a vertical rule separates it, or a strip of paper that no word crosses in the six lines above and below.
  A fleuron touching the initial below it is cut off at the
  narrow waist between them.
  An initial in pale red comes out of the black-and-white image as an outline in pieces, since the threshold there follows
  the brightness around each pixel, and no piece is as tall as an initial. So where nothing was found, strokes at least
  0.3 line heights broad (a bold stem has 0.2) and nearer in tone to the ink than to the paper are filled, and a whole
  piece that then stands like an initial is one. This only adds initials: with the strokes filled from the start, the
  flowers in the corners of the Missale's frames ran together with its thick rules into one ornament on 25 pages or more.
  A word beside or under an initial is sometimes read with a box that reaches over it ("cum" beside an S), and the
  ink in a well-read word is no decoration, so the initial was lost. Such a word first gets the box of its own letters:
  those right of a piece of ink at its start that is 1.8 line heights tall or more and stands with two fifths of its
  width in the box, when they are enough for the word. That holds only where the piece then turns out to be a drop
  cap. On every fourth page of the Missale: 12 more initials (1.8%), 25 words cut, none wrongly; on 108 dev and
  training books one word.
  Tesseract may also read a cap's upper half as letters ("ÆMWBláta" for "Bláta"): a piece with half to four fifths of its
  ink in words is a cap if it stands like one, unless well-read words hold it in two lines (letters that touch). And a
  vine or a frame's corner may reach around a cap, so that the two seemed one ornament: if the whole is no cap, each of its
  pieces is asked, and one that fills a fifth of its box with ink and has a word beside it is one. (A vine's loops fill 16%
  at most, the Missale's caps 26% at least; beside a corner there is no word.) On 784 pages of the Missale these rules
  took 145 more pieces for caps, 132 of them rightly, and lost none of the 3,851 found before; ten of the others are parts
  of large ornaments and stay in the image, in three a letter touches another line's.
- **Ornaments**: the other blobs, except those inside a line of three or more words and at most 3.6 times as tall as the
  words beside them (handwriting, a primer's capitals; a frame's corner that was read as "C" is 4 to 6 times as tall as
  the title beside it, and on 34 pages of the Missale it was lost to such a letter; a flower only 3.2 times as tall is
  told by the rule that ends in it, which no letter has) and those that run off the scan (the table under a photographed book, the gutter's shadow). Ends that thin strokes left apart join their ornament when they are level with it, near,
  and wider than a letter.
- **Frame corners**: the rings and strokes where the lines of a frame around the page meet read as "N", "Z", "IIN" or "C".
  A word at such a corner (within 1.5 line heights of where an upright and a level line longer than half the page end
  together) and not inside the frame is part of it when it lies between two lines of the frame or in strokes that run on
  beyond it. A folio number there has whole letters and stays. In the Missale that takes 844 words on 784 pages; the 128
  looked at, and all of three letters or more, are pieces of the frame. No word of the 52 dev books is touched.
- **Lines read across a picture**: where a picture stands between two words of a line, 4 line heights or more apart,
  the line ends at it, and what stands before it is a block of its own ("Introitus. Psal. 138." left of the engraved
  initial of Easter Sunday).
- **Signs before a word**: a single letter counts as no text, for a drop cap may be read as one; but one with a full
  stop, as tall as the text and right before a word ("V. Glória", as ℣ is read), is text and not a leaf of the vine
  beside it. On 110 pages of the Missale that brings back 9 of 565 such signs.
- **Dividers** (`find_dividers.py`): a line with a small ornament in its middle, between two offices or chapters. It is
  lower than a line of text, so its size does not tell, and Tesseract reads it as letters ("3E", "Lop", "REEE"); 38 of
  the 1888 Breviary's were printed so, in place of the ornament. Its shape tells: both ends are thin (0.2 line heights),
  0.8 line heights long or more, level, unbroken, and together 40% of its width, with something taller between them, over
  and under their line, and the shorter end is half the longer or more. A worn rule is lower than a divider (0.4 line
  heights) or wider (20): without these limits the Missale's frame was taken for one on every third page, with the
  heading beside it. Pieces up to 0.4 line heights apart are one divider. Where a word was read with a confidence of 0.9 or more it is text
  ("— 12 —"). Measured on every line read in both liturgical books and the dev pages (2,728 pages): no line of
  text has that shape. On half of both books it finds 72 dividers and four pieces of a chant's staves. (#24)
- **Pictures**: ornaments at least 4 line heights both ways with at most one well-read word in them, 2% of the page or
  more from its edges (on dev, pictures hold 0 or 1 such words, framed newspaper notices 16 to 90). A picture takes in the
  dots, lines and frame within a line height of it, up to the next line of text. A drop cap inside one is part of it.
  A corner of the frame around the page is none: an upright and a level line longer than half the page end in it. (On 59
  pages of the Missale of 1852, 49 corners became pictures without this, and one took a line of text with it.)

Words read out of a picture's shading are known by what surrounds them: a printed word has paper around it. One read with
less than 0.9 whose surroundings are darker than 70% of the brightest spot near it does not count as text here.

Then each page's words that are misreads of the decoration are dropped (those inside a cap, or
starting at its left edge with low confidence; those with 60% of their ink in rules or ornaments), with the
lines and regions left empty, and regions that fell back to an image but hold mostly decoration. Letters in
such a region that are no part of the decoration, such as a running title under a head band, are read alone and
become text, or stay an image of their own when they cannot be read. When unread ink lies between a cap and the first word beside it, that stretch is read again and the words
found there are put back.

Each picture becomes a figure region of its own, cut whole from the cleaned grayscale image (`pages/NNNN/pictureN.png`),
transparent only where a word that stays text stands. They are not shown by their ink like the
rest, because the black-and-white image has none in broad dark areas: an engraved cow lost its body. The benchmark cannot
see this, since it compares text only.

All the other decoration but the drawn rules becomes one figure region per page, a transparent image
of its ink (`pages/NNNN/decoration.png`). The black-and-white image leaves the inside of broad strokes white (its
threshold follows the brightness around each pixel), so pixels between two strokes that are about as dark as they are
belong to the layer too: otherwise solid drop caps came out hollow.

Last, over the book and only in stage 5, when both readers have read the words beside them, the drop caps get their
letters (`stages/complete_read/initial_letters.py`). A printer used the same few
sets of initials throughout, so the caps are first grouped into **designs** by shape alone: two prints are of one design
when their pictures (32 pixels tall) correlate by 0.76 on average, and no spot of 5 x 5 pixels differs by more than 0.45
in its share of ink. The second condition tells E from F and C from G, which share all but one spot. Without it, half of
the solid letters of five ordinary typefaces fell together; with it, none did, and of 415 initials of the Missale of
1852 only four stand in a group of another letter.

A design's prints settle its letter together. Each letter A-Z is put before the first words beside them (`prepend_initial`:
"Q" + "Uos" → "Quos"; the printed capital after a cap is lowered when the rest of the word is in lower case), and scores
the number of times the book prints the resulting words elsewhere (first words beside caps left out, since Tesseract
repeats the same misreading at every cap: "N illo" as "Nillo"), plus 3 when the word list has them too. Tesseract's reads
of the caps as one capital, in the page and alone (psm 10, scaled to 64 pixels, by the script model and each language
model), count as well; alone they decide only when they name the same letter for two of three prints. "No letter" is an
answer too: an ornament that stands where an initial does has whole words beside it. Where a design's letter is not
clear, each of its caps gets the letter that its own word and reads give, if that scores at least 3 and twice the next.
A reader may have read the cap into the word ("MUnera"). Two capitals and a small letter are no word's own, so the first
counts as a read of the cap and the rest ("Unera") as the word beside it.
The same words then settle two things more. An ornate cap can begin lower than the middle of its first line; where a line
a little higher makes a word with the letter ("S" + "Edérunt") and the cap's own line makes none ("S" + "advérsum") or is
missing, the higher line is its first. On the Missale 28 caps moved, 23 of which had no line, all rightly. And the
capital after a cap may touch it and go with it into its image: where the word beside a cap makes no word with it
("J" + "dica") and one capital alone between them does ("Judica"), that capital is put back; so is an I read as l
("D" + "lléctus"). Ten were restored, nine rightly.
The second reader sees the cap with the line and often reads the whole word ("Quod"), though the line prints "uod" only.
Such a capital has no ink of its own: its box is a pixel or two wide, or lies in the next letters' boxes. It names the cap,
also one whose design says nothing, and leaves the line, or it would be printed twice. Or it got half the ink of the next
letter: then it is much narrower than the book prints that capital elsewhere (at most 0.6 of its width for its height).
Half an "u" is as wide as a "J", though; so the capital and the next letter are measured together too, and are one
letter's ink when they are no wider than the next letter usually is and half the capital. Or the capital's box lies in the
drop cap's own. All this holds only where the printer set a small letter after a cap: where a capital follows ("PRæsta"),
a single one is the line's own, which touched the cap. In the 1888 Breviary some 750 initials had been printed
twice so, on hundreds of pages.
As long as such words are taken for whole, they also speak against the letter of their cap, and a design whose words are
whole is an ornament. On 109 pages of the Breviary with 343 caps, the last two rules brought the caps of known letter from
259 to 326; framed initials that had been set as B got their own L, P, F and A. (#26)
Where no word settles a cap's letter, it is the one read into the word beside it; but if that makes no word, and two reads
of the cap itself agree on another, it is that one ("Tructávit" beside an E).

Ornate initials in frames alike are taken for one design, whatever letter stands in them: the Breviary's E, F, L, P and B
were, and all were set as E. Where four or more different words beside a design's prints, and a quarter of those that say
anything, make a word with another letter only, the design is mixed, and each print gets the letter its own word gives.
(One word misread alike at every print is no such sign: "Ec" for "Hæc" in the Missale.) With both rules 2,251 of the
Breviary's 2,690 initials have a letter, 1,223 before; none of the Missale's 3,985 changed.

The letter is stored as the line's `initial`: the line's text, ALTO and the benchmark read the whole word, while the
LaTeX sets the words as printed beside the cap. The prints of a design with a letter and at least three of them are
kept with the page (`Page.initials`), for stage 6 to make a font of.

On 150 pages of the Missale, 350 initials of known letter, 313 of them with a line of text beside them: 277 right, 6 wrong,
30 left open. With every cap judged by itself, 194 were right and 11 wrong. On 60 other pages 285 of 393 caps, ornaments
among them, got a letter (227 before). Still missing:

- a second capital touching the cap that is all of its word ("IN illo": the N goes into the cap's image, and the text
  keeps only "illo");
- a misread first word ("Nclina" for "Inclina", read as "Nelina");
- a cap beside a staff of chant with a single line of text under it, since a cap needs two rows beside it.
