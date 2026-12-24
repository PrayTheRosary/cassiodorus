# Measuring

## The benchmark

`cassiodorus bench` runs stages 0-7 on gold pages of corpus books and scores body text and page
furniture separately with strict and adjusted character error rates; "perfect" means zero adjusted
errors. Gold is the text printed on the page, so `offline/evaluation/gold_text.py` drops what a transcription adds: notes
by Wikisource's editors (under the heading "Anmerkungen (Wikisource)"), the part of a footnote printed on the next page
(German Wikisource marks where it turns), and the DTA's repeats of a footnote at each of its marks and the names its
editors put over the entries of a lexicon (a heading of nothing but `<supplied>` text). Pages whose
transcription says it leaves something out (an empty TEI table, a `gap`, a passage kept on another language's
Wikisource) are not scored: what we read there would count as errors. Work happens on the dev split; the test split is scored only at checkpoints. See the README's
Corpus, Training and Scoring sections.

The page images are extracted from the books' scans once by each version of ingest and kept with the book, so a change to
stage 0 is measured too. `--same-as RUN` alone scores RUN's books with every stage run anew; use `--from` only for
quick trials of a later stage, never for the figures of a finished change. A run that keeps stages its own code would
have done otherwise says so in its summary, and so does `cassiodorus compare`: a fault in such a stage does not show.

Every `cassiodorus run` writes each stage's time and peak memory to `run.log` in its work folder. Run a
change to stages 3-9 on a whole book as well as on the benchmark's 12-40 page samples: memory and time
that grow with the book do not show on a sample.

`cassiodorus bench --from N --same-as RUN` reruns only the later stages on copies of another run's work
folders, and `--typeset` also compiles the pages and looks for each word of the scan near its place on them
(`offline/evaluation/typeset_check.py`): how well its letters fit once laid on their print measures the rebuilt fonts, how far
they stood from it the setting. Figures called
"line ink IoU" in these docs come from an older measure, which compared lines where they stood; the two do not compare. Experiments on stages 1-5 run faster with
`--set font_loop.fonts=0`; compare only runs that agree in it, since the word check changes the text.

## Looking at finished pages (`cassiodorus review WORKDIR`)

The benchmark compares text, and `cassiodorus typeset` ink. Neither says whether a page looks right. `cassiodorus review`
does what a reader would: it compares pages of the finished PDF with their scans by eye, and writes up the faults. The
code is in `offline/page_review/`.

1. **Rank** (`page_anomalies.py`). Every page is measured for eight kinds of anomaly: print missing, added or out of place
   (`typeset`'s findings), words over each other, small letters in a type the book hardly uses, color lost or added,
   blocks that nothing read, and words over more print than they say. `pages.json` lists the pages, the worst first. It
   takes about a minute for 800 pages and sends nothing out; `--rank-only` stops here.
2. **Choose.** The worst page of each kind in turn, so that every kind is looked at, and a few pages at random (`--pages 20
   --random-pages 4`), for the faults that no measurement sees. `--only 19 26` looks at these pages of the PDF instead.
3. **Look** (`visual_reviewer.py`). Google's Gemini gets the scan and the finished page, and the whole of
   [fidelity.md](fidelity.md) as it stands: what that page accepts is no fault, what it guarantees must hold. To change what
   the review reports, change that page; pages reviewed under other rules are asked about again. It answers with a list of faults:
   kind, place, what stands in the scan and what on the page, how bad, how sure. A page costs 2 to 5 cents;
   `--max-dollars` (1 by default) is the limit. Answers are kept: a page that did not change is not paid for again.
4. **Write up** (`fault_issues.py`). One issue for each kind of fault, with page numbers and short quotations and no
   pictures, drafted in `WORKDIR/review/issues/`. `--publish OWNER/REPO` opens them on GitHub with `gh`. While the issue
   for a kind of fault in a book is open, a later review adds its new pages there as a comment.

Pages leave the machine, so the command refuses to send any without `--public-domain`, by which you state that they may.
The key is read from `GEMINI_API_KEY`. The model can be wrong: read the drafts beside `review/pictures/` before you publish.

## Rebuilt fonts

`python -m cassiodorus.offline.evaluation.typeface_comparison REBUILT.otf REFERENCE.otf` holds a rebuilt font against another font
at the same x-height: proportions, stems and hairlines, and letter by letter the outlines (ink shared, weight, shape,
rounded corners), widths and side bearings, with the letters missing or mistaken. `--work WORK --style s0` also holds
both against the letters on the book's own pages, and `--picture OUT.png` draws them side by side. The nearest free
font for a book is in `corpus/typefaces.csv`, but a revival is a redrawing: only a page set in a known font shows
what the font builder itself changes.

`python -m cassiodorus.offline.evaluation.font_simulation FONT.otf --text TEXT.txt --out FOLDER` makes such pages and measures it:
text set in the font, printed and scanned in ten grades (clean, worn, soft, low resolution, black and white, too much ink,
too little, few pages, many misread letters, red print), labelled with the mistakes the readers make, rebuilt, and every
letter held against the true one. `--second FONT.otf` sets 28% of the text in another cut. "IoU" is the ink the median
letter shares with the true one, "worst" the worst tenth's, "whole" the share of prints set with as many pieces of ink and
of paper as the true letter. A change to the font builder should gain there and on real books: simulated soft scans once
asked for thinner letters than real ones have.

Since prints are sorted out by agreement and cut at solid ink (2026-12-23), over 13 kinds of book each (the ten grades
and three with several cuts):

| Letters of | median IoU | worst tenth | whole |
|---|---|---|---|
| 7 fonts it was developed on | 0.879 → 0.911 | 0.584 → 0.730 | 0.61 → 0.70 |
| 6 fonts it was never tuned on | 0.879 → 0.918 | 0.576 → 0.742 | 0.62 → 0.73 |

Line ink IoU on six dev books: Drude 0.714 → 0.756, Keller 0.757 → 0.792, *Church and State* 0.832 → 0.864, Darien 0.774 →
0.793, Marinetti 0.793 → 0.842, Colón 0.817 → 0.860; and on six more that no choice was made on: Kafka 0.754 → 0.763, Mayer
0.733 → 0.767, Pataky (Fraktur) 0.650 → 0.705, Le Cid 0.824 → 0.869, Garibaldi 0.809 → 0.844, Nam Kỳ 0.583 → 0.615. In the
1852 Missale, words of the main font against the gray page cut at half darkness: 0.845 → 0.878, the worst tenth 0.672 →
0.768.

`--typeset` scores against the black-and-white page, where sharp gray scans get
up to a quarter more ink than half way between paper and ink (Kafka 1925: 24%), so there it prefers a font that is too
fat; `typefaces` reads the gray page.
