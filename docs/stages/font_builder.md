# Stage 6: The font builder

Code: `stages/font_loop/font_builder.py`. The rules a finished font has to keep are in [../fonts.md](../fonts.md).

One font per style, from every glyph the readers and the clusterer labelled with a single letter:

1. **Measure.** Each print is warped from the gray page onto a canvas of fixed scale: its line's
   x-height (its type's, above; else the median height of the line's glyph boxes, its region's or page's) becomes
   100 px, the baseline a fixed row, the baseline's slope removed. Each line's paper and ink levels
   (90th and 2nd percentile of gray) map to 0 and 1, so a faint page weighs as much as a dark one. At
   most 400 prints per letter, chosen evenly through the book.
2. **Sort out, align and average.** (`stages/font_loop/print_agreement.py`) The prints under one label are never all alike:
   some are other letters read wrongly, marks, or letters cut in the wrong place, and often there are two cuts of type
   or more. Averaged together they give a smudge. So each print is centred on the ink centroid inside its cut and drawn
   on the canvas reduced three times (125 x 106 pixels), where the scan's noise and wear do not pull the alignment
   about, and the prints of a label are compared with each other:
   - The shape most of them agree on starts from the print that has the most others like it, not from the mean of all. A
     print belongs to it when their correlation inside the letter's cut (`cv2.matchTemplate`, to a fraction of a pixel)
     is close to what the others reach: from 0.72 to 0.9, by how well they fit. On most simulated books 99% of the true
     prints reach 0.87; misread ones have a median of 0.5 to 0.7. A shape of eight prints or fewer is held against the
     mean of its others each time, so that no print vouches for itself.
   - Prints left over that agree among themselves (three or more, 8% of the label's, correlation with the first shape under
     0.94) are the letter's second shape. A capital's first shape is the one with more prints in mixed-case words, which
     sets small capitals and the cuts of headings apart from the text's capitals. The second shape becomes a glyph of
     its own (`E.alt`), which the font maps to the private-use character U+F0000 plus the letter's code point
     (`model.to_alternate_character`).
   - Letters with few prints (60 or fewer) are held against the font's letters that are sure: a "k" that fits the
     book's "h" better than the other k's, or that has no ascender, is left out.

   Every print, not only the sample, is then aligned to its settled shapes, within 5 of the reduced canvas's pixels, or
   16 to the side when its cut is of an unusual width (Tesseract's boxes for thin letters often take in a neighbour),
   so that the spacing below measures every word from where its letters really are. The best 75% of the sampled prints
   that show a shape are averaged at full size.

   The glyphs are taken in reading order and the sample is seeded, so that repeated builds measure the same to within
   0.001 line ink IoU.
3. **Sharpen and trace.** The mean is as soft as the scan, and softer where its prints never line up exactly, so no
   single darkness cuts it right: low, a sharp scan's letters come out too fat; high, thin strokes break or vanish on a
   soft one. The blur is therefore taken out first (`stages/font_loop/shape_sharpening.py`; Richardson and Lucy's method, 20
   rounds: the ink that, blurred again, gives the mean) and the letter is cut at half the darkness of solid ink. All
   letters of a font have the scan's blur; it is read from the steepest edges of the commonest. Solid ink is measured
   inside the font's own wide strokes, because each line's darkest pixels, which set its scale, are darker than the ink
   of heavy or red type. It is one level for the whole font: a level of its own for letters that measured paler, many of
   their prints being red, made the Missale's e, s and t bolder than its u and n. Measured so, a soft scan's solid ink
   comes out darker than any of its pixels (up to 1.15). On simulated pages that is right, but two real German books
   lost by it (line ink IoU 0.756 → 0.730 and 0.794 → 0.785), so it is never taken for darker than the line's ink.
   Beside a letter's cut, and up to 4 reduced pixels inside it, ink counts as the letter's only where three quarters of
   its prints have it: in heavy type the mean of the letters that stand there left slivers at the cut. Half of the
   prints beside each neighbour (or beside none, at a word's start) must have it too: the Missale's j mostly follows e
   and ú, whose strokes stand at the same distance, and it carried a piece of them.
   On the canvas, rows beyond the print's line box (plus 0.05 x-height) are paper: averaged, the lines above and below
   left a faint band, which stage 9 then drew along the baseline of the line above. The glyph is the component with most
   ink between the median cut lines, plus components (accents, the dot of i) whose centre lies over it. It is enlarged
   four times and potrace turns it into curves, which become CFF outlines in font units (1000 per em, x-height 460).
   At the canvas's own size potrace follows the pixels: it needed a corner threshold (`alphamax`) of 0.5, which left
   the outlines faceted; enlarged, its default of 1.0 keeps the serifs.
   Before that, letters are made whole (`stages/font_loop/letter_wholeness.py`). Published fonts agree on how many
   pieces and holes a letter has; of the letters built from 8-page samples of 36 training books, a fifth had too many
   pieces. Where a scan is pale, a hairline falls below half darkness for part of its way and the letter in two. Such
   parts are joined along the darkest path between them, by a stroke with as much ink as the mean shows across it; a
   bowl still open is closed where a hole shows at a lower darkness; specks go, and cracks are filled. An accent or a
   dot is joined to nothing. That left 4% with too many pieces. In simulated books the share of prints set with the
   right pieces and holes rose from 0.68 to 0.76 (pale scans 0.33 → 0.39, soft ones 0.84 → 0.91, few prints 0.60 →
   0.74), and the overlap with the true letters stayed as it was.
   The letters are then made even among each other (`stages/font_loop/letter_evening.py`; the rules are in
   [fonts.md](../fonts.md)). A letter of an upright font whose stems lean, by up to 3°, is set upright. Capitals, figures,
   tall letters, short ones and those that hang below the line have a height each, told from where most of them end;
   a flat end within 32 units of its height, or a round within 24, is moved onto it, and the letter between its ends is
   stretched with it. Flat feet by the baseline stand on it, and rounds reach 5 to 22 units past the flat ends. Small
   bumps in flat ends are pressed to a fifth. Which ends are flat is known for the Latin letters, and measured on the outline
   for others: worn feet can look round. An accented lowercase letter gets the plain letter's body under its own accent,
   if the two are of one height within 40 units and of one width within 90: the end of a hairline may be lost in one.
   On books printed and scanned by the simulator, the letters' ends lie half as far from the true font's as before (the
   median: Old Standard 2.8 → 1.1 units, Theano Didot 2.7 → 1.0, a condensed face 2.2 → 0.6, italic 2.8 → 1.0). A face
   whose own feet are uneven loses its unevenness: IM Fell, copied from prints of the 17th century, 2.4 → 6.1. Sixteen
   published fonts pass nearly unchanged: their median letter moves by 0 to 5 units. Fraktur, which stands on points,
   is left out until that is measured.
4. **Space.** Every word gives one equation: its measured ink width equals the sum of its letters'
   ink widths plus their side bearings between them. Least squares (with a pull toward equal bearings
   on symmetric letters and toward a tenth of the x-height for rare ones) gives each letter's left
   and right bearing. It is solved five times, words that lie far off the last solution counting for less: letters cut
   in the wrong place had given one face a full stop wider than its own width. The median remainder per letter pair
   becomes a kerning pair where it is large, though at most 0.3 x-heights, and its prints agree on it. The space is the median word gap less the bearings around it.
   Letters whose outlines would still stand nearer than 15 units are kerned that far apart
   (`stages/font_loop/letter_gaps.py`): in published fonts next to none do, but where ink had spread up to a fifth of a
   book's pairs touched.
5. **Ligatures.** Letter pairs often cast as one sort (fi, fl, ff, ffi, ffl; Fraktur ch, ck, tz and
   long-s pairs) are averaged first as pairs. A pair whose averaged glyph is one joined piece of ink
   becomes a ligature glyph, which the font's `liga` feature substitutes for its letters (so the text
   keeps the letters), and its prints leave the single letters. A letter then seen too rarely on its own
   (German c, nearly always in ch or ck) is built from its prints inside ligatures, clipped to its cut,
   since the font needs it for the substitution to apply. Three letters are one glyph as well where both pairs in them
   are joined sorts: a printer with a joined ff and a joined fi sets "Officium" as f and fi, and an ff averaged from its
   first two letters would hold the i too. On a 6-page Fraktur book the joined ch, ck
   and ſſ raised the line ink IoU from 0.486 to 0.499. (Fraktur ſt and tz are separate in that face.)
6. **Write.** fontTools writes an OpenType CFF font to `stages/06-font_loop/fonts/<style>-pass<n>.otf`
   with its name, metrics (x-height, cap height), kerning and ligature features.
7. **Place** (`stages/font_loop/letter_positions.py`). Every print's glyph origin in the font is written to its `Glyph.origin`
   (a ligature's on its first letter), and the baseline it stands on to `Glyph.baseline`; stage 9 takes the type's size and spacing from them.
   Metal type stands unevenly, by about 0.02 x-heights up and down and along the line. Those differences are printed,
   not mismeasured: the left and the right half of a letter, measured apart, agree on them, and so do its upper and its
   lower. So a letter stands where it measured, unless it measured wrong (a thin l aligned onto the stem of the i beside
   it), which makes a line dance:
   - up and down, a letter that lies more than about 0.06 x-heights off the level of its word is brought back to it.
     Words have heights of their own, red ones being printed by themselves, but share the tilt of their line;
   - along the line, type does not overlap, but may stand wide, as between the syllables of chant. So the most letters
     whose gaps are the font's or wider count as measured well, and the others are put between them by the font's
     advances, plus the word's own letterspacing.

   Holding every letter to its word's level and to the advances looked steadier on a poor scan, but cost clean books
   0.03 to 0.09 of line ink IoU (Michelet 0.871 → 0.788).
8. **Move to the ink** (`stages/font_loop/line_placing.py`, after the word check). A recognizer cuts pale or touching words
   in the wrong places, and a letter measured from a wrong cut stands wrongly: "Novembris." in pale red half a letter
   too far left. So each line is set once in the finished fonts and held against the page: every letter slides within
   1.5 x-heights of its place to where it explains the most ink, all letters of the line together, in their order and at
   nearly the font's distances. A word moves only if its letters then explain at least 3% more of their ink; all others
   keep their measured places, which are finer. A word whose letters explain less than 60% of their ink even so, its cuts
   being crowded into a part of it, is looked for in its whole box, spread evenly through it and with the font's own
   distances anywhere in it. Each word is compared at its own height and by its own darkness: red words were printed by
   themselves, a little above or below the black ones of their line, and are paler. A word whose letters explain less
   than 85% of their ink where it was measured is also looked for up to 0.9 x-heights higher and lower, and moves there
   if they then explain at least 10% more. It has to fit worse again beyond that height: what fits better and better up
   to the last row compared is print of the next line.
   No letter may move out of its word's box by more than 0.75 x-heights, where other print stands.
   A line whose letters explain less than 85% of its ink is also set in the book's other sizes of the same
   type, and takes the one that explains at least 0.03 more: table entries and dates often measure a size too large.
   A line of fewer than 8 letters tells its size badly, so there it is the other way round: it has the size that most
   letters around it have, in its block or its column of a table, unless its own explains at least 0.03 more.
   A line whose few letters told no size gets the one that explains three quarters of its ink ("V. Glória Patri.").
   Headings in capitals are tried in the same way in each of the book's founts that has their letters, as wide as they
   are printed; and a letter whose font has two shapes for it takes the one that explains more where it stands ("DOMINICA
   XXI." with the X of the text's "xxi"). On those 60 pages headings went from 0.667 to 0.678.
   On 60 pages of the 1852 Missale 1,426 words moved, and the lines' ink IoU went from 0.714 to 0.720 (headings 0.569 →
   0.590, large type 0.582 → 0.614), 365 lines gaining more than 0.03 and none losing as much. Heights and the sizes of
   short lines came later: they set 655 words higher or lower, and 122 lines gained more than 0.03 while 2 lost as much
   (0.778 → 0.780). It takes 15 s there.
   A word whose letters stand on each other's print, less than 0.4 of the font's distance apart, is then laid out anew
   with the font's distances where that explains the most ink, when it explains 0.85 of the word's own there: on the 60
   pages "Postcommunio", "communis" and "Sanctorum" among others, about one word in 2,500.
   Last, the words of three letters or more with a letter that stands on more paper than ink are listed (`loop.json`,
   `words_doubted`), and the report names the pages that have the most: the first to look at. On ten dev books 162 of
   22,260 words were such, 16% of them misread where 1.4% of all are; the others were set in a wrong place. On the 60
   pages they are 81 of 39,481 ("xwv", "Tais", "osténio"). A misread word whose letters look like the right ones ("lorga"
   for "Iorga") is not found this way: the list holds 8% of all misread words.

On the 12 dev pages of Darien, *La Belle France* (21,262 glyphs), stage 6 takes about 55 s
with one page worker and 22 s with eight (`--workers`): the font builder's passes over the pages run in
threads, since OpenCV, which does nearly all of their work, runs outside Python; each pass's per-page sums are added in page order, so a
build is the same however many workers there are. From 100,000 prints on, centring and aligning run in worker
processes instead: their many small steps hold Python's lock, and a print took over twice as long to align
with eight threads as with one. The whole 1852 Missale's three text fonts (787 pages, 1.98 million glyphs) take 239 s
with four workers, 319 s before prints were sorted out by agreement (the correlation inside a letter's cut costs a third
of a phase correlation). A word set in the font from its letters predicts the measured word's ink width within
2.8% (median; 7.2% at the 90th percentile). Known gaps: accented letters with
few prints are noisy; a font has one second shape per letter, so of three cuts under one label (headings beside two sizes of
text) one is dropped; a style that is no typeface at all (the Missale's s1: handwritten notes and misjudged words)
still gets a font, of whatever its prints happen to agree on.
