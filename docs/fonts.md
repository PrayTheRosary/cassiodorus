# Fonts: the rules

Cassiodorus rebuilds a book's typefaces from the prints on its pages. A print is not the typeface. It is worn metal,
uneven ink and a blurred scan, so a font that copies its prints too closely copies those faults. This page lists the
rules a rebuilt font must follow, for the font generator (which builds it) and the corrector (which mends letters and
readings with it). How the code works is in [pipeline.md](pipeline.md), stage 6. What a finished book may and may not
change is in [fidelity.md](fidelity.md), and the rules here follow from it.

Each rule has a status:

- **In force**: the code does it.
- **In part**: the code does some of it; the table says what is missing.
- **To build**: agreed, not written.

Distances are in units: thousandths of the type size. In 10-point type, 10 units are a tenth of a point.

## Hard rules

A finished font may not break these. The exceptions below are part of them.

### Where letters stand

| # | Rule | Allowed error | Status |
|---|---|---|---|
| 1 | Flat feet (I, H, n, m, serifs) stand exactly on the baseline. | 2 units | In force |
| 2 | Each height is one height: flat-topped capitals, the x-height, tall letters, descenders. | 2 units | In force |
| 3 | Rounds (o, e, c, O) reach a little past those lines, all by about the same amount, and never stop short of them. | 5 to 22 units past | In force |
| 4 | Upright stems are vertical. All stems of an italic share one slant. | 0.1° upright; italic not settled | In force for upright fonts; italics are left as they are |

### Shapes

| # | Rule | Allowed error | Status |
|---|---|---|---|
| 5 | Serifs and bars are straight and level, without bumps. | 2 units | In part: slopes are levelled and bumps up to 8 units pressed to a fifth; larger ones are not |
| 6 | The main stems of a font's lowercase letters share one thickness. | 6% | Tried, not in force (see below) |
| 7 | An accented lowercase letter is the plain letter plus an accent: é has the e of the font. | none | In force, unless the accent touches the letter |
| 8 | Every letter is whole and clean. It has the right number of pieces and holes (o has one hole, i two pieces), and no specks, cracks or bits of its neighbour. | none | In force for Latin letters and figures; a large part or hole that does not belong stays, but for the next letter's under the hook of an "f" or the arm of a "T"; of two shapes of a letter, one without its dot is not kept; capitals of Fraktur may have loose strokes |

Rule 6 made letters worse. In published fonts only h, i, l, m, n, r and u share a thickness, within 5%; the bowls of b, d,
p and q are up to a fifth heavier, and an italic's l up to a sixth finer. Built on those seven letters alone and tried on
six typefaces under six kinds of simulated wear, it changed 109 letters and took 73 of them farther from the true ones.
The average of a letter's prints already has its own thickness, and evening it out loses what the type founder did.

### Spacing

| # | Rule | Allowed error | Status |
|---|---|---|---|
| 9 | Each letter has one width and one space on either side. Only the kerning of a pair changes it. | none | In force |
| 10 | Letters do not touch unless the book joins them, as in a ligature. | at least 15 units apart | In force |

### Exceptions

- **Fraktur** has pointed feet. They share a level, but are not made flat.
- **Italic** feet are curved. They share a level too, and are not made flat.
- **Sloped tops** (b, d, h, k, l in many faces) and **old-style figures** keep their design.
- **Accented capitals** were sometimes cut lower to make room for the accent. Rule 7 is for lowercase letters only.
- **Ornate initials** follow rule 8 only.

### When a letter does not fit

A rule may move an edge by about 30 units at most. A letter that is farther off is probably misread or badly built, and
forcing it would hide that. In this order:

1. Rebuild it from the same letter in the same face at another size.
2. If there is none, keep it as it is and list it in the report.

Status: such a letter is kept as it is (2), without a report. Borrowing prints from another size already works for rare
letters (see "Which prints count").

## Where the numbers come from

Measured on 2026-12-23 on 16 published roman and italic fonts (among them Latin Modern, TeX Gyre, Old Standard,
Libertinus, EB Garamond and GFS Didot), and on the five main fonts rebuilt from the 1852 Missale, before any of these
rules. "Farthest" is the letter farthest from its font's usual level.

| What | Published fonts | Missale, rebuilt |
|---|---|---|
| Feet, farthest from their level (rule 1) | 0 to 4 upright, up to 8 italic | 9 to 41 |
| Capitals' tops, farthest (rule 2) | 1 to 9 | 15 to 233 |
| Bottoms of rounds (rule 3) | 5 to 17 below the baseline | 4 to 15 above it |
| Stems off the font's own slant (rule 4) | 0 to 0.1° upright, up to 3.1° italic | 0.6° to 1.6° |
| Lowercase stems, farthest from the usual thickness (rule 6) | up to 6% | 5% to 10% |
| é, á, ó, ú against e, a, o, u (rule 7) | 0 | 13 to 56 |

- The largest figures for capitals come from letters that are misread or badly built.
- One published italic has stems up to 3.1° off its slant, so rule 4 needs a looser limit for italics.
- Capitals' stems are left out of rule 6: the measurement does not yet tell a stem from the bowl of a P or R.
- No Fraktur font has been measured yet. Rules 1 to 5 stay off for Fraktur until one has.

## Which fonts a book gets

All in force, though not every case is caught (see "Known faults").

1. **One font for each typeface, style and size.** Metal type of another size was a design of its own, with other
   proportions. Italic, bold, and the capitals used for headings each get their own font.
2. **Color is not a typeface.** Red and black words of one type share a font.
3. **A letter may have a second shape** when the book prints two, such as small capitals beside capitals. It needs at
   least three prints that agree, and 8% of the letter's prints.
4. **Restrained initials are a typeface of their own**, set as text. Designs of one height, within 6%, share a font. A
   design needs three prints. A pictorial one stays an image.

## Which prints count

All in force.

1. **A font is made from its own book's prints.** Outlines are never taken from a published font. A character the
   rebuilt font lacks is set in FreeSerif.
2. **Only prints that agree are averaged.** Misread letters, marks and badly cut letters are left out first; averaging
   them in gives a smudge. At most 400 prints of a letter are used, and the best three quarters are averaged.
3. **A letter with fewer than 8 prints borrows** up to 60 from the same typeface at another size.
4. **The scan's blur is taken out before a letter is traced.**
5. **All letters of a font are cut at one level of darkness**, so that none comes out bolder than its neighbours.
6. **Two letters become a ligature** only when the book prints them joined, at least five times.

## Spacing belongs to the font

LaTeX sets the text in boxes and justifies it. Nothing places letters, words or lines by hand, so spacing that looks
wrong is mended in the font. In force:

1. Each letter's side spacing is measured from all the words it stands in.
2. A pair is kerned only when at least four prints show it and they agree, and by 0.3 x-heights at most.
3. The width of the space is the book's usual gap between words. Justification does the rest.
4. A ligature keeps its letters in the text, so searching and copying still work.

## What the corrector may do

1. **It keeps what is printed.** Typesetters' mistakes and historical spelling stay. *In force as an aim, but not
   measured:* word lists help choose between doubtful readings, which could mend a printed mistake.
2. **Votes among similar shapes never change a letter's accent or case.** Plain letters outnumber accented ones and
   would outvote them. Accents that no reader knows are found in a step of their own. *In force.*
3. **A letter is changed by its shape only when that turns a non-word into a known word.** *In force.*
4. **A doubtful word is changed only when both agree**: the other reading is likely in this book, and, drawn in the
   book's own font, it fits the scan clearly better. *In force.*
5. **The hard rules come last.** Fonts are built again after every round of corrections, and every font built goes
   through the rules, so that no correction can break one. *In force.*

## How a font is checked

1. **The finished file is measured**, and the report (`fonts` in `out/report/report.json`) lists the letters in too many
   pieces or with an open bowl, those whose feet are off the font's line, and the pairs that touch. *In force for rules
   1, 8 and 10* (`stages/emit/font_check.py`).
2. **Published fonts must pass.** Run on one, the rules may hardly change it. If they do, the rule is wrong, not the
   font. Checked by hand on 2026-12-23: the median letter of 16 fonts moves by 0 to 5 units. In 15 of them nine letters
   in ten move by 7 units at most, in EB Garamond by 13. A few letters move by 15 to 25, such as old-style figures, W and
   some flags. *Not an automatic test yet.*
3. **Simulated bad scans.** `python -m cassiodorus.offline.evaluation.font_simulation` prints pages in a known font, smudges
   and scans them, rebuilds the font and compares it with the original. A new rule must not make that worse. With rules
   1 to 5 and 7, the ends of the letters come nearer to the true font's (the median, in units: Old Standard 2.8 → 1.1,
   Theano Didot 2.7 → 1.0, a condensed face 2.2 → 0.6, italic 2.8 → 1.0). **IM Fell gets worse, 2.4 → 6.1.** It copies
   prints of the 17th century, uneven feet and all, and the rules even them out.
4. **Real books.** The rules are tuned on training books only, and confirmed on dev books.

## Known faults

- A typeface that is uneven by design loses that (see IM Fell above).
- Bold is sometimes merged into the regular face: the headwords in Pataky's dictionary, a heading in Krafft.
- An initial that touches a word's box can be lost before it reaches the font builder.
- A heading's capitals often have few prints, so their fonts are the roughest.
