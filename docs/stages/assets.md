# Stage 6: Assets

Figures, and regions kept as images, are cropped into `out/images/` (`stages/assets/crop_assets.py`): from the
master, turned and scaled as stage 1 did it, when the scan is in color (`stages/assets/page_color.py`), else from the
cleaned grayscale image. The page's paper is made white as in stage 1, channel by channel, wherever the page is
stained or in shadow, except on a page that shows none (a dark plate to its edges). The decoration layer of stage 3
keeps its transparency and gets the page's colors.

**Print showing through** (`stages/assets/leaf_back.py`) from the leaf's other side is taken out of pictures. Its
tone does not tell it from an engraving's fine hatching: a rule by tone cleared the letters around ornaments, but not
those touching them, and took hatching with it. What tells it is the page printed on that side, the one before or after:

- The page's faint marks are compared with both neighbors, mirrored, turned by up to 1° and shifted, then fitted
  closely. A neighbor is the back when the paper is darker on its print than right beside that print in 45% of the
  places looked at. In a breviary of 1888 this finds the right side for 34 of 35 pages with pictures and leaves one
  alone. In the Missale it finds 30 of 40 and leaves seven with little to see alone; on three it takes the side that
  the leaves around them speak against. Where the true back is found it shows in 48 to 98% of the places, the wrong
  side in 52% at most. On 11 sample pages whose neighbors are missing, a false one never passes 34%.
- Faint marks on the back's print become white. Ink of this side stays with its soft edge (0.35 mm), and so does
  shading, which goes on beside the letters.
- Only pages with pictures are searched, about 1.3 s each. Layers of ink alone and text set in type have no such marks.

**Inks** (`stages/assets/ink_colors.py`). Rubrics are red in liturgical books, and the finished book has to show it:

- Each letter's color is measured against the paper of its own line, since scans have color casts and paper
  yellows, and compared by hue and strength (Lab a and b) with the ink most of the book is printed in.
  An ink's color is that of the letters' darkest pixels, since the fonts are set in solid ink: with the soft edges in
  the mean the Missale's red came out paler, (222, 60, 62) for (221, 43, 46).
- Letters 30 or more away from it are gathered by hue into the book's few other inks; an ink needs 20 letters. All
  words in an ink get exactly the same color, and the usual ink is written as black.
- An ink reaches from its commonest hue to where its letters end or those of the next ink begin, 30 to 60 degrees to
  either side. The Missale's red spreads over 20 degrees, a breviary's of 1888 over 90, which a fixed reach of 30 cut
  into a rose and an orange.
- The rest of an ink can be paler: a letter is in it from halfway between its own page's black and that ink. On a page
  of thin red print on yellowed paper (a breviary of 1888) this marks 637 letters instead of 271; on 14 pages of
  two missals with strong reds, no letter changed.
- How strong an ink is, is measured on each page as well, since its red can be paler than the book's best: on the
  calendar pages of that breviary words lie either within 9 of the black or beyond 12, but half the way to the book's
  red is 16.6. Of 20,097 words 118 more are red for it ("dupl.", "comm.", "Prid."); in 84 of them held against the scan,
  two were wrong ("1.", "xix."). On 59 pages of the Missale, with its strong red, 2 of 25,729 change, both rightly.
- One or two letters beside red print take on some of its color in a scan. Where only the page's own, lower limit
  marks them, they need 0.6 of the way to the ink, or a neighbor in the line that is in it ("B. M. V.").
- A word may change ink once: after its first capitals, signs or figures ("Deus" with a red D), or where two words were
  read as one ("Ps.Beátus"). Else it is in one ink, by the average over its letters: a thin letter or a full stop alone
  shows too little ink to tell. On 37 pages of the breviary 591 words had letters on both sides of the limit, and
  107 change ink now, nearly all of them words with a red capital.
- A sign in another ink that was read into the word after it is a word of its own: in the Passions of a missal a red C, S
  or † says who sings ("CRespóndit" is "C Respóndit"). It is one when what follows begins with a capital and the book
  prints it elsewhere as a word; so "PAramenta", a drop cap read as a letter, stays whole. In the Missale 40 are parted,
  33 of them rightly; the other seven are misread drop caps ("DRæsens" for "Præsens").
- A thin rule at the edge of a scan can look gray. A side of a frame that meets two others of one ink at its corners is
  in theirs: this gives 5 of 37 pages of the breviary back their red top, and changes none of a missal's 19,185 rules.
- A gray scan, or a book in one ink, is written without colors.
- Drop caps count as words of one letter, so a red initial is set in the same red as the rubrics.

On 9 pages of an 825-page missal, 23,097 letters fall into two groups: nearly all within 10 of the usual ink or
beyond 55, with 61 in between. In 21 dev books in one ink that were scanned in color (about 150,000 letters), none
reaches 30; of the 40 past 20, 39 are in photographs under uneven light. How often a word gets the wrong ink has
not been measured: that needs pages marked by hand, from a public-domain book with red print.
