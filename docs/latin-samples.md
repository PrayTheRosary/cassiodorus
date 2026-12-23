# Latin-script samples: what they show (2026-12-18)

> A record of that day, not of today: the books have not been run again since. Columns, side notes, verse numbers, dirty
> scans, tables and the second reading have all been worked on since then ([status.md](status.md)).

The dev set (milestone1.csv) is mostly single-column prose. To find what it misses, two sets of books with
harder layouts were run through the pipeline as it stood at 76f076c890:

- **Scored:** `corpus/samples-latin.csv`, 16 public-domain Wikisource books outside milestone1.csv (dev
  split). These are two-column folios, facing translations, critical apparatus, verse numbers, dictionaries
  and dirty scans, in la, fr, es, it, nl, pl, pt and en. To run them:
  `python3 -I corpus/download.py --list samples-latin.csv`, then
  `cassiodorus bench --name N --split dev --list samples-latin.csv`.
- **Looked at, not scored:** five 12-page cuts from local scans. They are not in the repo, and no gold
  exists for them. They cover:
  - a two-column Migne Patrologia volume with gutter section letters;
  - a Rolls Series chronicle with side notes and two-column footnotes;
  - a Latin decree collection;
  - a Teubner-style edition with line numbers and apparatus;
  - an English textbook.

## Scores

Bench `lat-b` on the 16 books gives **11.5% adjusted CER on 138 pages, with 0 perfect**. For comparison,
dev is 4.4%, with 67 perfect of 850 pages. Thirteen pages were not scored because their gold covers only
part of the page.

| book | CER | main cause |
|---|---|---|
| Pliny, Epistulae (1870) | 58.9% | gold omits the apparatus; we read it as body text |
| Priscian v.2 (1859), 1 page | 51.3% | gold has a fragment of the page plus citation notes |
| Statius, Loeb (1928) | 28.3% | gold omits the English notes; the Latin itself reads well |
| Crampon Bible (1923) | 26.2% | layout: verse numbers, two columns, poetry indents |
| Histoire anonyme, Latin and French (1924) | 20.3% | superscript note numbers misread; section numbers dropped |
| Víctimas del Chic (1892) | 12.9% | speckled scan; whole paragraphs dropped as low-confidence images |
| Huizinga (1919) | 9.8% | image fallback; colour scan |
| Verne, pt (1886) | 6.2% | library stamp; gold writes ā where the print has ã |
| Viollet-le-Duc t.7 (dictionary) | 3.6% | small notes, Roman numerals with small capitals (XIIe) |
| Bouquet t.4, 1 page | 3.5% | probe found no language (Latin function-word rate 0.03) |
| Łepkowski (pl) | 3.1% | |
| EB1911 v.3 | 2.8% | one page at 46% (a table or plate) |
| Pulci (it) | 2.8% | |
| Marco Polo (es) | 1.1% | |

Pliny, Priscian and Statius are inflated by gold that leaves out notes. Their real fault is the same as
issue 1 below: notes are not marked as notes, so the bench cannot score the body without them.

## Issues, most damaging first

1. **Footnotes, apparatus and side notes are never typed.** RegionType has FOOTNOTE and MARGINALIA, but
   no stage assigns them; everything is text or heading. This has four effects:
   - notes are read in the middle of the body (left text, left notes, right text);
   - two-column footnotes are read across the column rule;
   - side notes get merged into body lines;
   - a note number at the foot ("(1) E. Dub. 1, 2.") becomes a signature mark.

   It is seen in Pliny, Statius, Viollet-le-Duc, Crampon and all the local scans. Fix: in stage 5, a
   region below the text block, set smaller (by x-height) and starting with a marker, is a footnote; a
   narrow region outside the text block's columns is marginalia. Order: body, then notes, per column. The
   bench can then score body and notes separately, which also fixes the gold-coverage inflation above.

2. **The image fallback uses low confidence to mean "not book text", and it cannot tell the cases
   apart.** It is right for a library stamp at the foot of a page. It is wrong for body paragraphs on a
   speckled scan: on one Víctimas page, five of six regions became images and the page lost 80% of its
   text. On 52 of 138 pages some region fell back.
   - With the fallback off (fallback_below 0), Víctimas improved from 12.9% to 7.8% and Bouquet from 3.5%
     to 1.9%.
   - Verne got worse, 6.2% to 11.3%, because the stamp was read as text. The total moved 11.5% to 11.7%.

   Fix: decide by position, not by confidence alone. Inside the text block, keep the text and flag it.
   Outside, a low-confidence region is a stamp or ornament and stays an image. Before reading, also
   remove speckle noise (connected components much smaller than the x-height) on dirty scans.

3. **Two-column pages with gutter marks.** Migne-style section letters (A B C D) in the gutter let
   Tesseract join lines of both columns into one full-width "heading". The right column's first line
   is then read before the left column's text. Gutter letters also become stray regions, or get glued to
   words ("€ 515"). Crampon shows the same with verse numbers between columns and poetry indents: 44
   regions on one page, in the wrong order. Fix: find column gutters from the page's vertical whitespace
   profile, split any line that crosses a gutter, and treat a lone letter or number in a gutter as
   furniture.

4. **Line and verse numbers.** Margin numbers are found only when Tesseract makes them separate
   regions, so many are glued to text: "12pete", "160 Vidisti", "15seque". Other times they are dropped
   where the gold keeps them: Crampon's "7." and "10." are body text, and so are Histoire's "[27.]".
   Fix: split a leading or trailing number off a line by the gap and alignment it shares with other
   lines' numbers, not only within one region. A per-book setting would decide whether verse numbers are
   text (Bibles) or furniture (Teubner line counts).

5. **Superscript note references are misread or lost.** Histoire's [1]…[5] come out as ^ ? * or nothing;
   the local chronicle gives "hæc,'regni" and "°Ethelbaldo". Fix: find raised small glyphs by baseline
   and x-height in stage 4, and emit them as note references.

6. **Letters outside the language's alphabet.** In the local Latin scans the Latin script model writes ı
   ł Ą Ç Ý € and ü. Over the dev set our bodies contain 309 dotless ı, which no language there uses; 292
   of them are in Pataky's lexicon. They also contain Polish, Lithuanian and Croatian letters in French and
   Polish books (ž đ š ė ł). Fix: per identified language, a set of letters to allow. A
   letter outside it is re-read with its alternatives, or mapped to its nearest allowed letter (ı to i,
   ş to s) when that makes a dictionary word.

7. **The probe's missing-letter rule trusts misreadings.** One local Latin volume dropped lat because
   "it cannot write æ ı", but ı is a misread i. A Latin and English chronicle dropped both eng and lat
   for æ, leaving the bare script model. Fix: count only letters plausible for the script and the
   candidate languages, so ı is never evidence for Latin. Keep a language model when the missing letter is
   one the script model can add as a reread (æ).

8. **Latin function words are weak.** Latin function-word rates are 0.03 to 0.10 against about 0.28 for
   English. Bouquet's two-column Latin found no language at all, and the probe read only one page.
   Fix: enlarge the Latin function-word list (et, in, est, ad, cum, non, quod, qui, quae, sed, ut, per,
   ab, ex, de, enim, autem, vel, sive). For two-column pages, probe more pages.

9. **Headings and furniture.** Spaced or small-capital headings are typed as text: "ARTICLE IV.
   AUTHORITY.", "DE CASIBVS.", and dictionary headwords with numbers. Running headers merge with page
   numbers ("CANTO QUARTO. 67"), and stanza numbers become stray furniture. The furniture CER on pages
   whose gold records furniture is 53%. Fix: type centred lines that are short and spaced, or set in
   capitals, as headings. Split a header line at the gap before a final number.

10. **Facing translations are probed as one language.** Histoire (Latin and French) found only la,
    because the probe pages were all Latin. Statius found en and la, which is right. Fix: probe both
    pages of a spread, and allow languages per page or per region.

11. **Smaller points:**
    - Crampon's DPI is estimated at 126, which is too low for its type size (the DPI estimate is
      already a backlog item).
    - Roman numerals with superscript small capitals (XIIe) are read as "t", "i" or dropped.
    - The Verne gold writes ā where the print has ã, a gold transcription issue to normalize or exclude.
