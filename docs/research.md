# Research

What experiments and other projects have taught us, kept so that nobody has to find it out again. How the pipeline
works today is in [pipeline.md](pipeline.md).

## Telling misread letters by shape

Measured on 12 pages of a French dev book (Darien, *La Belle France*): 20,550 glyphs, 168 of them misread by Tesseract.
Each glyph is marked right or wrong by aligning the page's letters with gold.

- **Cuts.** Tesseract's glyph boxes are roughly right but drift at ligatures (the "ffl" in
  "siffleur") and at some letter pairs. On worn scans letters both touch and break, so cutting by
  connected ink fails too. What works: cut by columns, move each boundary between neighbours to the
  column with least ink, then re-cut against the letters' average shapes on each pass. A glyph must
  be framed by its cut, not trimmed to its ink, or a sliver of a neighbour shifts the whole shape.
- **Passes improve the clusters.** Over three passes, glyphs fit their letter's average shape more
  closely and false flags fall by about a third (530 to 362) while misreads caught stay level.
- **Misreads are concentrated.** Two systematic confusions are 43% of all misreads: "c" for "e"
  (42) and "," for "." (31). Only 69 of the 168 lie in words the word list rejects; 53 are in real
  words and 52 are punctuation.
- **Average shapes are too blunt; nearest neighbours work.** Average shapes blur the thin crossbar
  that tells "e" from "c", and a letter Tesseract often misreads contaminates its own average.
  Comparing each glyph with its nine most similar glyphs (finer grid, centred on the ink, slightly
  blurred) finds 52% of misreads, including all 42 "c"/"e" confusions, though with many false flags.
- **Corrector rule.** Change a letter only when (1) its neighbours almost all carry another label
  and almost none carry its own, (2) the change makes a word in the word list, and (3) where the
  original word is already a real word, at least 90% of neighbours agree. On pass 3 this changes 56
  letters, 44 of them correctly (79%). The false changes are mostly capitals taken for lowercase
  ("La", "Il") and dropped accents ("où").

## Rules, dividers and tables

Measured on 70 books (1,150 pages, December 2026), before rules were drawn as lines and tables set as tables:

- Of 834 rules, 87% are one plain straight stroke, 7% are broken by the scan, 3% are double and 2% bend a little: nearly
  all can be drawn as lines.
- Of 803 long strokes, 334 touch the edge of the page. Of 6 drawn at random 5 were the border of the scan and one a
  printed frame, so the edge alone does not decide.
- Of 519 text blocks kept as pictures because nothing read them, about 180 hold no ink, a rule or a strip of the page's
  edge, 255 hold letters and 85 are mixed.

## Ink as a check on the text

On ten dev books (22,260 words), of the 1% of words whose letters explain least of their ink, 13% are misread, ten times
the usual share; they hold 9% of all misread words. Most misread words fit their ink all but perfectly ("lorga" for
"Iorga"), so this finds places to look at, not corrections.

## Greek and Cyrillic

Whole pages, 6 a book, with the installed Tesseract models: Greek (`ell`) 8.2%, 10.4%, 11.3% and 36.8%; Kobrynska 2.4%
with `ukr`; the psalms 9.6% with `rus` and 18.0% with `ukr`, so the book probe has to choose the model.

## What other projects do (survey, 2026-12-22)

Looked at for methods we could use; read about, not run. "Idea" means our own code after their method, without a new
dependency. The rest needs the maintainer's approval.

| Stage | Project (license) | What it has that we lack | Verdict |
|---|---|---|---|
| 3 | [fête](https://zenodo.org/records/24602222) (Apache-2.0, 250 MB), a model for Kraken 7.3, which we have | reads each line with the whole page in view, tolerates badly cut lines, 33 languages with Greek, Russian and Ukrainian. Its reported error rates mix handwriting and print, and test pages are not kept apart from training | **in use** as second reader; not yet tried for #4 and #5 |
| 3 | [AT-ST](https://arxiv.org/abs/2104.13037) | trains a second model on the lines the first one read with most confidence: up to 38% fewer errors on print | idea, with the Tesseract training we have; try on one long book |
| 3, 4 | [shape redundancy](https://arxiv.org/abs/2508.14557) (code without a license) | corrects letters by the book's own shapes only. Helps a weak reader (33.2% → 32.0%) and *harms* a good one (6.1% → 6.6%), but flags a good one's errors better than chance | a shape may flag a letter, but something else (a known word) should agree before it is changed, as our word check asks |
| 4 | [img2bez](https://github.com/fontgarden/img2bez) (Apache-2.0 or MIT, Rust) | outlines as a type designer draws them: points at the extremes, straight stems, few points; made for clean images | idea: do it on our averaged letters, after potrace; compare with the known typefaces |
| 4 | [Uigurica](https://github.com/ozgur05/uiguricafont) (no license) | per letter: how often each pixel is inked, how much the edge varies, how sure the shape is | idea: report the same, so weak letters are known |
| 5 | [Origami](https://ceur-ws.org/Vol-2723/long20.pdf), [eynollah](https://github.com/qurator-spk/eynollah) (Apache-2.0) | neural networks find printed rules (level, upright, and between table columns), and the reading order and the joining of blocks respect them; eynollah also learned the reading order | respecting rules is done (stage 5), and Origami's three kinds of rule are worth copying; the networks would be large new dependencies: only to compare with, offline |
| 5 | [TableVision](https://arxiv.org/abs/2610.17448) | checks a table's figures by its own printed totals | idea: our tables are data already (`out/tables/`) |
| 6, 7 | [archive-pdf-tools](https://github.com/internetarchive/archive-pdf-tools) (AGPL-3.0) | splits a page into black ink, its color and paper, each packed its own way: 3 to 15 times smaller | idea for the size of our PDFs |
| after | [HIPE-OCRepair](https://arxiv.org/abs/2607.08143), [EditVeto](https://arxiv.org/abs/2611.05539) | language models that correct text; the best were trained on such text, all tend to change what was right, and their score ignores spelling conventions | not for us: they normalize, and see no image. EditVeto's gate, which judges each change by itself, is what our word check does |
| all | [FineBooks](https://finebooks-bhl-ocr-leaderboard.static.hf.space/index.html), [a study of Greek editions](https://arxiv.org/abs/2605.27750) | open vision-language models read old Antiqua well, but invent fluent text and lose the place of words | not in the pipeline; perhaps offline, to find pages worth a look |

For stage 1: [BookNet](https://arxiv.org/abs/2601.21938) flattens photographs of an open book with a neural network that
looks at both pages together. [bleed-through-cleaner](https://github.com/AdrianoEttari/bleed-through-cleaner) (Apache-2.0)
removes show-through from one side alone, without the other side of the leaf, by sorting a page's tones into groups: made
for manuscripts, but worth comparing with our own step on a printed page. We found no project that rebuilds a book's
typefaces and sets its pages again with them.
