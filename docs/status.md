# Status and next steps

Read this before picking up work; [pipeline.md](pipeline.md) says how things work, and git history how they got there.
Last revised 2026-12-24.

## Where things stand

- **Text.** Every stage runs with real tools. On the dev split the core books have an adjusted character error rate of
  0.655% on 836 pages; the 18 newer books kept to confirm changes had 4.596% on
  213 pages (run `fin-var`). Every line is read twice, by Tesseract and fête. (An earlier 0.645% rested on page images
  that a version of stage 1 no commit holds had cleaned; two pages make the difference.)
- **Fonts.** The book's typefaces are rebuilt from its own prints, one font for each size, style and fount of capitals,
  and one for each set of drop caps. [fonts.md](fonts.md) has the rules they keep.
- **Setting.** Letters, words and lines are never placed by hand, a design rule of the maintainer: blocks are LaTeX text
  boxes, and the font carries spacing, kerning and ligatures. If plain setting misses the print, polish the font or the
  type's size. Tables are LaTeX tables of the printed size.
- **Whole books.** Two are the test: the Missale Romanum of 1852 (825 pages, archive.org `10496511bsb`) and a Breviary of
  1888 (966 pages). `cassiodorus typeset` holds the finished PDF against the scan and lists print that is missing, added or
  out of place. Of the Missale's 825 pages, run from stage 0, print was missing on 152, added on 43 and displaced on 400.
  Most of the added ink is a false alarm on dark engravings and the binding.
- **Models.** Release `models-v1` is on GitHub; `cassiodorus fetch-models` sets up `models/`.

## Next steps

The aim is fidelity to the printed page ([Scope](pipeline.md#scope)) and lower error rates on dev, without fitting the
pipeline to it.

**Seen on whole books**, the most visible first:

- what `cassiodorus review` found in the Breviary: table headings printed sideways (#21), words and numerals misread
  (#23), print of the back beside pictures (#24), letters that collide (#25);
- in a calendar whose red lines are printed over black ones, entries are lost (the Missale, PDF page 34);
- frames: corner vines read as letters, corners partly missing;
- lines that mix two sizes of type are set in one (14 in the Missale);
- small letters where the reader mixes cases in capitals ("CREDITAE"), and letter shapes in fonts with few prints;
- in faint tables a 4 is read as 1, tables printed sideways on their page are not found, nor small ones of single letters
  whose rules the scan broke into crumbs (the 1888 Breviary, PDF page 24);
- a handwritten note on a printed page is read as text where Tesseract is sure of it;
- several rows of a heading read as one line; "Æc" beside an initial H read as "Ac"; a second capital touching a drop cap;
- pages in another typeface than the book (a supplement) are set in the book's own;
- chant is kept as pictures, by design, with its text set under it.

**Recognition:**

- *Tables* ([stages/tables.md](stages/tables.md)): many in other books are still missed, and none is carried on to the next page.
- *Preprocessing*: spreads are not split; pages warped differently at the top and the bottom; a strip of the facing page;
  photographs in uneven light.
- *Columns* parted by white space alone, when Tesseract mixes them; captions beside text.
- *Lines and signs*: layout sometimes merges two lines of a low-resolution scan; Fraktur quotation marks (» «) are often
  read as a space or as ".
- *One typeface per book*: books that mix Antiqua and Fraktur need it told region by region.
- *Church Latin*: fine-tuning Tesseract's `lat` would gain æ, œ and the acutes. More proofread sources are needed (#3).
- *Greek and Cyrillic* (#4, #5): recognized but off; first figures are in [research.md](research.md).
- *Structure*: paragraphs, headings and footnote links are not analyzed.

**Colors:** the share of words in the right ink is not measured yet (it needs pages marked by hand). Books with a third
ink or with text on a tinted ground have not been seen. ALTO does not give the color of a drop cap's letter.

**Fonts:** letters with few prints have wavy edges; a font has one second shape per letter; a style that is no typeface
(misjudged words) still gets a font; letters are not evened in Fraktur, which stands on points.

**Tools:** a container image and a devcontainer are proposed, not approved.

| Issue | Where it stands |
|---|---|
| #2 shared missal | the Missale of 1852 is free to use; `corpus/download.py` does not fetch whole archive.org books yet |
| #3 Church Latin with proofread text | open |
| #4 Greek, #5 Cyrillic | first figures only |
| #6 dictionaries | Pataky, 64% of the errors then, is read from a better scan: 26.7% → 0.93% |
| #7 newspapers | Marburger Zeitung 7.8% → 0.35% |
| #8 tables | Krafft 8.3% → 1.8%, the Documenti 9.4% → 2.2%; the worst tables are now in the Sarawak Gazette |
| #9 Vietnamese | 16.1% → 4.6% without new training |
| #10 corrector speed | done: it searches neighbours only for letters it may change |
| #18 Tesseract 5.5.6 | undecided |

## Working economically

Agent sessions pay for their whole context on every call, so:

- one session per topic; read the page of the stage you change, not all of them;
- let scripts summarize errors and logs into about 20 lines;
- try an idea on the affected books with `bench --from`, then run all of dev from stage 0 once per batch of ideas;
- start long jobs in the background and wait once, rather than checking on them;
- a run loads its code as it goes: before you edit, start it from a copy of `src/`;
- never run a benchmark beside a whole book: the memory guard has stopped the book that way.

## External services

Gemini (Google AI) compares finished pages with their scans in `cassiodorus review` ([measuring.md](measuring.md)), and may
be used for draft transcriptions to cross-check against ours. The rules:

- the user's key bills their account: try about 20 pages first and report the cost before doing more;
- public-domain pages only;
- the key is read from the environment variable `GEMINI_API_KEY`, never written to files or logs;
- only from offline tools, never under the `local` profile;
- plain HTTP from the standard library, with a generic User-Agent.
