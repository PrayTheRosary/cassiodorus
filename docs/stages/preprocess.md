# Stage 1: Preprocess

Many scans claim a resolution that cannot be true: a default of 72 dpi, which would make the pages 34 inches high, or 600
dpi and pages as small as playing cards (27 of the 70 dev books). It gives the finished pages their size, and the
black-and-white copy its window. When the claim would make a page's letters higher than 2.9 mm, or the page
lower than 4.5 or higher than 24 inches, `stages/preprocess/scan_resolution.py` estimates the resolution from the heights
of letters and page, which vary little from book to book, and flags it. On the 43 books with believable claims the
estimate is 11% off at the median. A large folio cannot be told from its pixels: state its resolution with
`--set preprocess.dpi=N`.

`stages/preprocess/clean_pages.py` makes the gray and black-and-white copies that later stages read:

1. **Grayscale and scale.** Small print on low-resolution scans is enlarged until letters reach the
   target height (`target_letter`, off by default); Tesseract reads best at about 20-40 pixels.
2. **Clear the scanner bed.** Dark areas that touch the scan's edge and stay in its outer 15% are painted as
   paper. Once a page is turned, its bed is no longer upright; Tesseract then took whole pages for one
   picture and lost words (Kraszewski: 1.1% CER, 5.2% turned with its bed, 1.5% turned without). A dark area that
   reaches further in may be a picture, and in uneven light shadowed paper is as dark as a bed: both are left alone.
   A white bed beside toned paper goes too, wherever it lies, since nothing printed is much lighter than its paper:
   Tesseract's threshold parted the white from the paper and read nothing (Poincaré: 49.1% CER → 2.5%; a
   Vietnamese schoolbook: nothing read → 7.5%). Only areas wider than the bright halos of a sharpened scan count.
3. **Deskew.** At the right angle the tops of a line's strokes fall on the same few rows, and so do the
   bottoms. `measure_skew` finds each stroke edge to a fraction of a pixel, in the middle of the page
   (borders hold scanner bed and gutter), and takes the angle, up to 4 degrees, whose counts per row
   are the most concentrated. When it beats every clearly different angle by less than 6%, the page is
   left as it is. Checked against the slope of recognized lines on 423 dev pages: median error 0.017
   degrees and 23 pages off by more than 0.15 (sharpness of the whole page's row profile: 0.084 and 68). The idea of scoring stroke edges comes from papero-engine. A page is rotated only
   when that is 0.15 degrees or more (`preprocess.min_rotation`): a smaller skew drifts a few pixels
   across a column, which Tesseract absorbs, while rotating resamples every pixel. On the Missale
   sample (pages skewed 0.05-0.1 degrees) rotating cost 1 to 4 points of CER. On dev, 0.15 did a
   little better than 0.2 (36 errors fewer, 6 more, in 850 pages).
   **Lean.** On a page that curls into the gutter, has a crease or lay at a slant to the camera, the lines at the top
   and at the bottom lean differently, and no single turn makes them level; the finished page would copy their slant.
   On 853 dev pages they lean apart by more than 0.5 degrees on 89 and by more than 1 on 29. `estimate_lean` takes the
   angle in seven overlapping parts of the page's height. Where they differ by 0.3 degrees or more, every row is
   straightened by the angle found at its height, in the same resampling as the turn (`straighten`), but only if the
   strokes of the whole page then line up at least 1.05 times better than after any one turn: pages where hatching or
   a table misled a part gain less. Checked against the slopes of the lines read on 140 dev pages, 80 of them picked
   because they lean: 64 straightened, 63 better, the usual slope of a line 0.28 → 0.06 degrees.
   **Curl.** Where a page curls into the gutter, the ends of its lines rise or fall. On 99 of 830 dev pages the first
   or last letters stand off the line through its middle by more than 0.15 of the x-height, on 26 by more than 0.25
   (Keller and Krafft most). The strokes of an upright strip of the page fall on the same rows as those of its middle,
   only higher or lower: `estimate_curl` cuts the page into 40 strips and, from the middle outwards, places each where
   its strokes fit best, at most 0.2 letter heights from its neighbour. On a page of several columns each is measured
   against its own middle: a column set a little lower than its neighbour is no curl. No text is read for this; against
   the letters read, the usual error is 0.01 of the x-height. Each column is then moved by its strip's place, in the same
   resampling as the turn and the lean, when that moves some letters by 0.07 of their height or more and makes the
   strokes line up at least 1.02 times better. On 200 dev pages, 130 of them picked for their curl: 121 straightened,
   119 better, the worse end of a line 0.17 → 0.04 of the x-height. A curl of 1.2 pixels or less is left: on
   Versluys, scanned at 100 dpi, resampling letters 7 pixels high for it cost 25 errors in 1,060 (the only such book on
   dev). Not handled: a curl that differs between the top and the bottom of the page, and letters that are narrower in
   the gutter. Known limit: where the white gap between
   two columns is not recognized (4 of 59 pages of the Missale), the columns are measured as one, and one of them may
   be moved as a whole by a pixel or two (index 38: 2 px).
4. **Make the paper white.** Every page is divided by the tone of its paper, so shadows, stains and yellowing go
   and what is cut from the page has no ground of its own on the finished one (`estimate_paper_tone`, `flatten`). The tone comes
   from a morphological closing at quarter size, which takes the print away. A dark picture would pass for dark
   paper there and be bleached. But light and stains change gradually and a picture starts at an edge: an area darker
   than the paper around it could have become over that distance counts as a picture, and the paper under it is
   filled in from what surrounds it. A page that is mostly picture is left as it is. The three liturgical
   books with red print keep their inks (at most 2 red letters more or fewer on a page).
   **What lies outside the page** goes with it, since on white paper it would be read or cut out as a picture: the
   scanner bed (on a page in shadow only once the paper is even: before, the paper is as dark as the bed, and left
   dark, a table around the page moves Tesseract's threshold until faint print breaks up), strips added to the scan
   with a library's label (`clear_label`: one even tone from side to side), and the edges of the leaves below
   (`clear_edges`: narrow strips along the scan's edge, dark over most of its length, up to clean paper or print). A
   long dark line with print on its outer side is no such edge but a staff or a rule, and stays: without this check the
   words under the last staff of a missal's page went with it. Known limit: on a small scan, letters that stand in the
   gutter's shadow can lose about 3 pixels (Missale 1962, p. 342). Dirt that does not reach the scan's edge, or runs
   along less than half of it, also stays. In a
   photographed book the facing page shows beside the page, and its line ends were read as text: what lies beyond the
   fold is cleared (`clear_facing_page`: the gutter is a band in the outer fifth of the width, dark from top to
   bottom, with something lighter beyond it; only on pages in shadow, 11 of the 12 dev pages that show one). It must
   fade like a shadow and the scan must cut off what lies beyond, so that side notes behind a rule, the outer column
   of a table or a printed frame stay. Tried on all 937 dev pages, in shadow or not, it covers no word of a page that
   has no facing page. Its settings come from one book, Nam Kỳ, and are unproven on others. The shadow on the page's
   side of the fold stays, since lines may begin in it. This
   step comes first, so that the turn, the lean and the curl are measured on the clean page.
   `--set preprocess.flatten_spread=40` evens only pages whose brightness varies by more than 40 gray levels.
5. **Binarize.** Sauvola thresholding makes the black-and-white copy, in the gray copy's frame. The
   local mean and spread come from OpenCV box filters; scikit-image's version gave the same pixels
   but ran slower on several threads than on one.

The master is kept untouched. Spreads (two pages in one image) are not split yet, and a page is not
dewarped beyond its lean and curl. Margins and page sizes are evened
out in stage 9 ([emit.md](emit.md)).
