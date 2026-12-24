# Stage 2: Layout, and the book probe

Before any page is laid out, the **book probe** (`shared/engines/book_probe.py`)
decides once for the whole book which Tesseract model to use:

1. Pages at 35%, 50% and 65% of the book are read with Tesseract's Latin and Fraktur script models,
   all six reads at once.
2. The book is Fraktur when the Fraktur read's mean word confidence leads by more than 0.05.
   Function words cannot decide this, since each model reads the other typeface well enough. Only when just one of the
   two reads shows a language is it that one.
3. Languages come from function-word rates (`shared/text/language_identification.py`), or for Vietnamese from its distinctive
   letters (ơ ư đ and the stacked tone marks).
4. If no language is found, the Vietnamese model is tried. It wins only if it finds a language, reads
   more function words, and its confidence beats both the Latin read and 0.5.
5. If there is still no language, the Greek, Cyrillic and Hebrew models are tried. One wins only with
   a higher function-word rate, text that is really in its script, and a higher confidence than the
   best read so far.

The result picks the model per book: a language model plus a script model (`deu+Latin_ce`), a
script model alone (`Latin_vi` for Vietnamese), or Fraktur with `frk` for German. Our fine-tuned
models (`toolkit.FINE_TUNED_MODELS_BY_SETTING`) are used whenever they are present in `models/tessdata_mixed`.

A language model is then dropped if it cannot write letters the book uses. Tesseract's `lat` model,
for one, has no æ, œ or ú, so liturgical Latin read with `lat+Latin` came out as "Ecclesise". The
script model's read of the probe pages is compared with each language model's alphabet (its LSTM
character set, cached in `models/alphabets/`). A letter counts when it is used at least 3 times, in
0.1% of the letters, inside words of two letters or more, and in at least two different words, so a
symbol read as a lone "Ø" does not count. On the Missale sample, dropping `lat` brought CER from 9.1%
to 6.9%.

The probe's choices are kept in the book (`Book.decisions`), so a stage run later, in another
process (`--from 3`), reads with the same models.

Layout itself is one full-page Tesseract run per page (page segmentation mode 3). It gives regions,
lines, baselines and text in one pass. This is done around it:

- **Staves are taken out first** (`shared/engines/music_staves.py`). Tesseract reads notes as letters, and a staff that runs
  up to a rule between columns made it read straight across both. A staff is a set of level lines, one usual distance
  apart, that run the width of a column; worn lines are followed over their gaps, and one too faint to be found counts
  when its place between the others has some ink. Text rows and frames are told apart by what stands on the lines.
  Tesseract gets the page and its columns with the staves painted over; the words under the notes stay, and so does a
  drop cap that the clef's stem runs into. In stage 4 each
  staff is kept as a picture in a region of its own: chant (4 lines or fewer) or music. On the 60 test pages of the
  Missale, lines that run across the rule between the columns fell from 91 to 5. On 1,150 pages of
  the 70 dev and check books it finds none.
- **Columns with a printed rule between them are read one by one** (`shared/engines/ruled_columns.py`). Tesseract
  often reads straight across the rule, so that every line mixes two columns. A long thin vertical stroke with lines
  of text on both sides divides the page: what stands above it, the columns, what stands below. Where it
  runs into the letters of a title, and these into an engraving, its longest narrow part counts. The rule is followed
  over its worn parts until a line of print or a printed line crosses it, and the cut bends with it, since letters
  stand close by. A title over the columns can be spaced so wide that the cut would pass between two of its letters,
  and was read in halves ("ORDO", "MINN" for "ORDO MISSÆ."). So the rule also ends where two letters 1.8 times as tall
  as the columns' tall ones stand level and near each other across its line, with no rule printed between them (titles
  on 12 of 825 pages of the Missale; none on 937 dev pages). Letters no larger than the columns' own end it when they
  stand nearer to each other than 0.6 of the space between the columns ("EJUSDEM PRO SANCTIS AD LIBITUM." in a breviary
  of 1888). Level means that their heads or their feet are, as a J goes below the line; and a letter between the two is
  no rule unless it stands where the rule would ("Duplex 1. classis", with the line through the figure). Where the columns are less than 1.5 letter heights apart, as in many newspapers, this tells nothing, since a
  word space is as narrow. The cut is moved into the nearest blank row; lines of a frame around the page do not count
  there. A printed line across all columns ends them too: under it a newspaper's serial story starts again at the left.
  Rules close together, or one beside a picture or at a frame,
  divide nothing, so tables stay whole, also inside a column. Columns with only white space between them are left to
  Tesseract: a gutter cannot be told from chance by its width alone.
- **Footnotes under a column go behind the other columns** (`shared/engines/footnotes.py`), as the text runs on in the
  next one. A line with smaller type below it is not enough: newspapers have such lines between articles (52 of 113
  lines across columns on dev). The print below must also begin with a footnote mark, a figure, a star or a short raised word.
  A footnote that goes on from the page before has no mark; it moves when a later line under the same line begins with
  a raised one, and else stays in its column.
- **Print that was passed over is read again** (`shared/engines/unread_print.py`). Ink the size of letters outside every
  word shows where Tesseract left some out: beside drop caps, between rules, at the edge of a narrow column. Each such
  area is read by itself, without the read words, drop caps and rules around it. What reads with a confidence of 0.7 or
  more joins its line or block, or makes a block of its own; noise and pictures read at 0.6 or less, and only lines of
  4 letters or more that read clearly are kept from such an area, or whose surest words do. Within a line that is
  kept, doubtful words of 3 letters or more stay too. When a part of the page has few lines or none, the page's usual line height says what a letter is:
  in the strip above the columns that holds only the running title, Tesseract often reads nothing. A drop cap that was run together with the
  words beside it, and so misread, gives way to them. What is found inside a word that was already read is a leftover of
  its letters.

- **A caption beside other text is read alone** (`shared/engines/side_captions.py`), and so is that text. Tesseract reads
  straight across from a caption to the text that runs around its picture, or from one caption to the next, and types
  of two sizes in one line are misread as well. The place is known by a white strip that runs down between the two,
  with a picture over the caption: ink of which little was read as words. The text on the other side has to keep the
  edge that it has beside the picture; text that goes on under a picture in full width has a space there only by
  chance. Each side counts as read alone unless that is clearly less sure than the mixed reading: then the cut went
  through words. The caption makes a block of its own after the text beside it. Parts of a page that printed rules
  divide are left as they are.

Stage 3 takes the lines of each region from that read (the
cached hOCR file) rather than reading the page again. With
`engine=kraken`, Kraken's baseline segmenter does layout instead; the probe still picks the typeface.
