# Stage 4: Font loop

`stages/font_loop/loop_control.py` holds the loop's control flow. Two settings choose its parts:

- `font_loop.glyphs` (on by default; `--set font_loop.glyphs=0` turns it off): shape clusters and the
  neighbour corrector (`stages/font_loop/glyph_clusters.py`, below).
- `font_loop.fonts` (on by default; `--set font_loop.fonts=0` turns it off): the font builder
  (`stages/font_loop/font_builder.py`, [font_builder.md](font_builder.md)). It builds one font per style and stage 7 sets the text in them. The finished fonts then check the doubtful words
  (`stages/font_loop/word_check.py`, below; `--set font_loop.check=0` leaves that out).

With the font builder, a book has a roman style and, when at least 20 words call for them, an italic
and a bold one (`stages/font_loop/text_styles.py`). A word's slant is the horizontal shear, from -10° to 30°, that makes its
ink columns sharpest. Roman and Fraktur words measure 0° (a few -2° to -10°: round letters), italic
ones 11° to 23°: on the English dev pages, 1,505 of 1,592 words measured 0° and every italic word 9°
or more; on the French and Fraktur dev pages, 2 of 4,173 words measured 8° or more. Words of 8° or
more are italic, and so is a short word (under 3 letters) between two italic words. A font's fit
cannot tell italic from heavily inked roman; slant can.

Bold (`stages/font_loop/bold_words.py`) is told by the width of a word's strokes: twice its ink over the length of its
outline, as a share of the x-height, against what is usual for its size of type and its page. How heavy bold is differs:
1.7 times the text's weight in one dev book, 1.24 times in a breviary of 1888, whose headings ("Ad Sextam.") a fixed
limit of 1.4 missed. The words of plain text spread by 4 to 6%, so a bold one is 4.5 of the book's own spreads heavier
than usual, and as one in thousands is so by chance, bold is a stretch of words with six letters or more. When these are
at least 20 words and 0.2% of the book's, whole lines nearer to their weight than to the text's are bold too. In books without bold
type at most 0.4% of the words are taken for it, while the headings of those with it (Canada, the Catalan ordinances,
the Marburg newspaper) are bold. Small capitals are not told apart yet. Stage 7 falls back to FreeSerif Italic or Bold for a
letter the style's font lacks.

**Sizes** (`stages/font_loop/type_sizes.py`). Metal type is cut for each size: the Missale's small print has other
proportions than its text, and one font averaged from both fits neither. The lines of a book, counted by the height
of their small letters, stand in heaps (14, 16.6, 19.7, 23.7 and 37 pixels in the Missale). Heaps with hardly a letter
between them are sizes, and each has fonts of its own: `s0`, `s1` and `s2` for the commonest, `s0-1`, `s2-1` and so on
for the next. A book whose scans differ in scale has one wide heap, and so one size. All lines of a size on a page get
the same x-height (`Line.x_height`), where each had its own measure before, up to 4% off its neighbour's. A smudged or
pale line that measures as another size than its block's is of the block's when its letters are as wide as those. A line
of figures or two capitals is measured by them, each figure against its own height, since old-style figures differ. The
reader often gives a small letter the box of an accented or tall one beside it, or of the whole word; such boxes do not
count, and a line of few or uneven letters is of the size that most of them are about as high as. (The Missale's
"spícias." measured 36 pixels for 24, just the height of the Canon's type, and was set 1.5 times too large, as were some
40 lines in 200 pages.) A height that a book has only a few lines of is no size of the book, but it is one on its page,
if the letters are as wide as it asks for: the Missale has the words of consecration (59 pixels) and the Canon's rubrics
(30) so. Page numbers are of one size, taken together. A letter that a style has fewer than 8 prints of borrows some
from the nearest size (`TextStyle.kin`).

A line is a heading in capitals if at most a tenth of its letters are small ("... PONTIFICIO ASSISTENS etc. etc.").
Headings in capitals are sorted into founts by the height and then the width of their capitals, against the same
letters in the text: `c0`, `c1` and so on, each with its own font from 60 capitals up. The Missale has nine, among them a
narrow and a wide one of the same height. A heading in the text's own capitals keeps the text's font. A fount's font
is built from its own letters alone, however few: the text's are of another design and mostly heavier, and where they
stood in for rare ones, single letters of a heading looked bold. A title may be the
only line in its type. Where its capitals are 60 pixels high or more, one print shows a letter well, so 8 capitals are
enough for a font: "MISSALE ROMANUM", "LEONI DECIMO TERTIO". Until then
such lines had letters of the text, or of print a quarter as high, scaled up. Each keeps its own measured height, since
two titles 5% apart are two sizes of type. When a heading's lines are placed, only
type of up to 2.5 times its size, or as much smaller, is tried for it.

Before the first pass, **words are cut between their letters** (`stages/font_loop/letter_pieces.py`). In good print most
letters stand by themselves: where a word has as many large pieces of ink as letters, the cuts go between the pieces.
That is so for 73% of the words of the Missale and 59% of the Breviary's sample. Tesseract's cuts were more than 0.3
letters off in a third of them, and after the whole loop 3 to 6% still were. Two faults can make up for each other (two
letters touch, another is broken), so such cuts count only within 0.5 letters of the letters' usual places. The loop
does not move them again.

Other **words cut a letter off are cut again** by those places (`stages/font_loop/letter_widths.py`). Tesseract's boxes for
a word's letters are often shifted by one: where the "M" of "Maji" is pale in the middle, its halves get the boxes of "M"
and "a", and each letter after them the box of the one before. In a sample of the Breviary that held for a quarter of
the words, and for 178 of the 184 "Maji" in its calendar, whose "a" became the font's "j". A word's letters share its
width as they do in the book's other words, each different word counting three times at most. A word with a cut further
than 0.3 letters from its usual place is cut there, at the column with the least ink nearby, unless that takes more ink
than its own cuts. (Of the words 0.6 letters off, Tesseract's cuts ran through three times the ink of the usual ones; of
those that agree, through the same.) A letter with an accent that stands in fewer than five words has the width of the
letter without it: the "Ë" of the only "NOË," had been given one of its dots, and the comma the rest. A letter's box
also takes in the ink half-way up its line, which every letter has: 0.15% of the letters (3,000 in the Missale, most
often "i") had a box of their dot, accent or foot alone.

Each pass of the loop:

1. **Decides the words' styles**: italic, bold, size and fount, as above.
2. **Refines the glyph clusters**, one cluster per letter of a style, seeded from the labels, and cuts the letters again:
   Tesseract's boxes often hand a letter's edge to its neighbour (the "o" of "Mon-" drawn inside the "n"). Each boundary
   beside a glyph that fits its letter's average shape poorly (1.2 times the median distance) moves to wherever both
   neighbours fit best, anywhere between the two glyphs' outer edges. Pass 1 does so in up to eight rounds: the first
   three revisit every boundary, later ones only those beside a glyph that moved. Running sums along the line give all of
   a boundary's candidate shapes at once, and a large book's pages are cut in `--workers` processes. Line ink IoU:
   English dev 0.806 → 0.822, French 0.768 → 0.778, Fraktur 0.796 → 0.834, Le Cid 0.830 → 0.861, Colón 0.824 → 0.855,
   Vietnamese 0.558 → 0.594, Missale 0.789 → 0.804.
3. **Corrects glyphs** whose image fits another letter better than its label (a "c" that is really an "e"; "The glyph
   corrector" below).
4. **Measures the match**: how well each line's glyphs fit their letters' average shapes.

No part reads the fonts of the pass before, so the fonts are built once, after the last pass
(`FontLoopParts.fonts_each_pass`). A word whose script changed would be read again by a recognizer for the new one, but
no part changes a word's script yet.

After a pass that changes no word's style or script, the loop stops when no cluster changed either and
nothing was corrected, or when the match with the scan improved by less than the profile's minimum
gain, even if some cuts still move (a few hundred shift back and forth on every pass without
improving anything). Otherwise it stops at the
pass limit. After the last pass the finished fonts check the doubtful words once.

## The glyph corrector (`glyphs`, on by default)

Each glyph is compared with its nine most similar glyphs in the book (`stages/font_loop/glyph_clusters.py`), and changed
when nearly all of them carry another label. The rule is strict: letters only, no
change of case or accent, only a non-word may become a word, never a real word another real word, a
word printed three times in the book counts as real, and words broken at a line-end hyphen are left
alone. Why neighbours and not average shapes: [../research.md](../research.md), "Telling misread letters by shape". CER on 40 gold pages per dev book, against the same books without it:

| Stratum | Off | On |
| --- | --- | --- |
| French (8 books) | 1.527% | 1.497% (every book better or unchanged) |
| Other Antiqua (en, de, it, da, sv, pt, pl, ca, ro; 14 books changed) | 1.249% | 1.244% |
| German Fraktur | 2.503% | 2.503% |

With the letters cut again in the first pass it gains more: 29 of the dev books better, 4 marginally worse.

What its false changes come from:

- **The word list misses period spellings and inflected forms.** In Portuguese of 1912, "azas",
  "emfim" and "matto" were right; the modern list rejects them. In German, adjective endings in
  "-em" ("leckerem", "feinſtem") are missing, so "m" becomes "n" ("leckeren"). Then the "non-word to
  word" rule offers no protection. Fix: word lists from the train split's proofread texts, per
  language and period.
- **Shapes are compared at a fixed size, so width is lost.** "m" and "n", "l" and "a" look alike
  once each is scaled to the same box. Fix: compare each glyph's width and height (relative to the
  line's letter height) with those of the letter it would become.

The good changes are the ones the scan supports: "Bölkern" to "Völkern", "Nichtung" to "Richtung",
"gefommen" to "gekommen", "f" to "ſ" in Fraktur, "protundo" to "profundo", "yous" to "vous".

## The initials' fonts (`stages/font_loop/initial_fonts.py`, on by default)

Drop caps are type too: a missal has a few sets of them, used on every page. The prints of each design that stage 3
found are averaged, traced and written to a font exactly as the text's letters are. Designs of one height (to within 6%)
make a face, `initials0`, `initials1`, ...; a letter with a second design of that height goes into the next face, and the tail
of a Q or J does not count as height. Every print gets its face, origin and baseline, stage 6 finds the ink it is printed in and takes it out
of the page's decoration image, and stage 7 sets it as text just before the word it begins. These stay in the
decoration image, as printed:

- prints that a word reaches into ("IN" set so close that the N is in the I's box), or unlike their design's average;
- designs with fewer than three prints, or drawn in more than 60 pieces, which are pictures.

On 40 pages of the Missale of 1852, 281 drop caps and ornaments in their place were found, 197 of them prints of 20 designs with
a letter; 182 are set as text in three faces, red and black as printed, and the fonts take 3 seconds to build. One design of three
prints has the wrong letter (an I run together with the N beside it, taken for T), but those prints stay images.
`--set font_loop.initials=0` leaves all drop caps in the image.

## Accents that the readers do not know (`stages/font_loop/accent_marks.py`, on with the glyph corrector)

Both readers are nearly always right about á, é, ó and ú, but Tesseract has no ǽ, and fête misses a third of those in the
1852 Missale: "quæsumus" stood there 189 times beside 827 "quǽsumus". After the last pass, before the fonts are built,
the strip from 0.95 to 1.95 x-heights above each letter is compared with the mean strips of the typeface's plain and
accented prints of that letter. On 130 Missale pages the two stand 15 times their spread apart for æ, and 10 to 12
times for a, e, o and u. Where at least a tenth as many plain letters bear the mark as were read with it, and 2% of the
plain ones, the readers do not know the letter, and those prints get it. So 147 æ of 2,318 became ǽ on these pages, all
of the 41 nearest the bar rightly. For a, e, o and u it is 0.1 to 0.3%, and there the ink above is of the line above, a
rule or dirt. On 98 benchmark books it acted on one at first: 17 r become ř in a Czech book ("Trebíč" → "Třebíč"), all
rightly. Read again with better boxes, two more had letters changed. In a Polish novel 96 e become é, rightly as far as
looked at, and its errors fall from 70 to 28. In Pataky's dictionary 85 a became ä, all wrongly: its headwords are larger
than their lines, and reach into the strip themselves. A letter whose strip is dark right above the x-height, by 0.25 more
than its typeface's plain letters are, is therefore left alone (2026-12-23).
Marks below a letter (ç, ț, ę) are not looked for, nor is i, whose dot is in the way.

## ℣ and ℟ (`stages/font_loop/versicles.py`, on with the glyph corrector)

A versicle and its response are marked by V and R with a stroke through them. Both readers give the bare letter, or W.
The prints of a V or R that stands alone before a point are laid on the same typeface's capital from the beginnings of
words. When they add at least 1% to its ink, and lack no more than a quarter of that elsewhere, they are the sign; then
each print is told from the letter by the stroke's own pixels. On 130 Missale pages the lone V adds 7.2% and lacks 0.1%,
the R 1.7% and 0.1%; lone S, N, I and B differ by nothing. 340 of about 363 signs are found, and none of the plain "V."
and "R." became one; most of the missed ones are a page of small blurred print. It changes nothing in 98 benchmark
books, none of which has the signs.

## The word check (`stages/font_loop/word_check.py`, on when fonts are built)

The glyph corrector votes on one letter at a time, and cannot turn "rn" into "m" or decide between two real words.
Once the fonts are built, the word check takes whole words:

1. **Other readings.** `letter_confusions.py` lists the letters recognizers read for others, by script ("c" for "e", "m" for
   "rn", "c" for "c'"). It is counted on train books alone:
   `cassiodorus bench --name NAME --split train --pages 8`, then `cassiodorus confusions NAME`.
2. **Likely ones.** A reading is tried when the book prints it at least three times as often as the word that was read;
   being in a word list counts as one print. Words read with a confidence of 0.95 or more, single letters, and
   the parts of a word split at a line's end are left alone, and so are numbers. Where the second reader's word took
   the place of another that Tesseract had read (`Word.find_first`), that one is tried too, whatever the confidence.
3. **The scan decides.** The word's own ink is cut from the page: pieces that run in from the lines above and below,
   from the words beside it or from a rule are left out. Each reading is drawn in the font of the word's style at
   20 pixels per x-height, and its columns are matched with the scan's, a little stretch allowed. The word
   changes when another reading is nearer by 5% (10% from a confidence of 0.9), or by less the more often the book
   prints it, but never when it is farther. A reading that only takes an accent away must be nearer by 20%: that is the
   direction in which old spellings ("cêra") would be modernized. The new letters take the place of the old ones by
   their widths.
   **"e" and "c"** are the exception. Where a scan lost the hairline of an "e", or its PDF shows one letter by the
   other's picture ([ingest.md](ingest.md)), the drawn readings are about equally far or the wrong one is nearer, and
   both readers are sure of it ("elassis", "dicbus"). So the likelier word is taken,
   however sure the reader was, unless it is more than 10% farther: when the word lists know it and not the word read, or
   know neither and the book prints it five times as often. A word that is in the lists stays: "eum" is one, and so is
   "cum". In 64 training books that was right 9 times and wrong once ("Academie" in an English book); for other letters
   the lists were mostly wrong.
4. **Between the two readers.** Where they differ, fête is right seven times as often, so Tesseract's word returns only
   for a reason that the two are known to give. It must have been read with a confidence of 0.7 or more. If the words
   differ in accents alone, or in a figure read as a letter ("1." and "l."), its word must be nearer by 8%; if they
   differ in other letters, it must stand in a word list where fête's does not ("cloaks" and
   "eloaks"), and be at most 10% farther. Accents that only Tesseract saw return so, never those that only fête saw.

On 28 training books (8 pages each) the readers differ on 1,090 words of which one is right: fête's 956 times,
Tesseract's 134. The rule mends 48 of these and breaks 6, about the same on either half of the books; the error rate of
13 books fell and none rose (all pages 2.707% → 2.692%). On dev, with a doubled letter beside initials gone too,
0.657% → 0.649%: 21 books better, 4 worse, the most by 0.012 points.

With the fonts built, against the same runs without the check (2026-12-22):

| Books | CER without | With | Books better, worse |
| --- | --- | --- | --- |
| dev, 836 core pages | 3.473% | 3.441% | 38, 1 (by 3 characters) |
| the 18 new books, not used to set the limits | 5.867% | 5.838% | 15, 2 |

The worst is a Sicilian-Italian dictionary (15 characters), where nearly every word is rare. On the whole Missale of
1852 the check takes 22 s with 4 workers, needs no memory beyond the book, and changes 2,381 of 361,428 words. Of 84
changes drawn at random and read against the scan, 67 were right, 1 broke a right word and 16 changed one misreading
into another (a ℟ read as letters, "hoec" into "hoe" for "hoc").

What the numbers behind it say (dev books, words judged against the gold):

- Neither half is enough alone. Counts without the font broke more words than they mended (56 against 34 on 15 books,
  below a confidence of 0.9), and by shape alone nearly one correct word in ten loses to some other word.
- Stray ink was the largest source of wrong changes: it made words look wider, and the wider reading won ("Dómine" for
  "Dómini"). Leaving it out took the check from 238 words mended and 52 broken to 365 and 50.
- Readings that add or swap an accent are the surest (88 mended, 2 broken: "juž" → "już", "incît" → "încît").
- The size at which words are compared, the blur and the stretch allowed hardly matter. Weights fitted to shape, counts
  and confidence did no better than these limits on books left out of the fit.

Changes are listed in the stage's `loop.json`, under `words`.
