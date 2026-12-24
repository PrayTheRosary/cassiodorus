# Fidelity

## Explanation

Errors are introduced into scanned PDFs of books in two different places: the scanning process, and the original typesetting. While this pipeline intends to reverse all effects of scanning, certain changes may be made to the original typeset.

## Accepted Variation

- Page color is always set to white, regardless of the original page color of a book.
- Wobbly lines, including red and black text misalignments (which are very common) are corrected.
- Very specific spacing of characters will be approximated to the extent that LaTeX text boxes can. LaTeX text boxes can meaningfully represent the breadth of typesetting decisions with regards to spacing.
- Smudging and uneven inking are corrected.
- Subtle variations in text color are not guaranteed to be retained. For example, we cannot guarantee that gray and black text will be distinguished from each other.
- Printed rules (eg in tables, column dividers, borders) will be represented as even lines rather than as pictures.
- Dust, foxing, speckles, and dark scan borders will be removed. Periods and accents will not.
- Watermarks (eg digitized by Google) and library may be removed.
- Print showing through from the other side of the leaf must be removed.
- Margin sizing and overall page sizing will be evened out.

## Guaranteed Invariances

With respect to fidelity to the original books, we intend to guarantee:
- All used font faces will be faithfully reproduced - if a different font is used for a piece of text, that will be reproduced.
- Borders and ornamentation will not be removed.
- One page in the scan = one page in the output
- Each line of text in the book will correspond 1-1 with a line of text in the output book - and each line will have the same text.
- Overall positioning of letters on the page, as much as they can be while keeping chunks of text in single LaTeX text boxes.
- Color (excluding subtle variations as mentioned above) will be matched.
- Historical spellings and orthography will not be corrected.
	- No: ſ -> s
	- No: æ -> ae
	- No: œ -> oe
	- No: œ -> æ
- Textual mistakes made by the typesetters will be retained.

## Further Rules

- For more 'restrained' initial letters, these will be kept as text. For more fancy initial letters, these may be rendered as images.
- Handwriting will be rendered as images since hand-writing is added after the fact to a book and is an artifact of a specific physical book rather than the intent of the typesetters.
- One printed font -> one .otf file. No separate .otf files for letter spacing, yes using LaTeX to represent letter spacing.
- Things we can't represent or can't read will be kept as images, never deleted or turned into OCR garbage.
	- Chant / music (all future targets for dedicated LaTeX support) will be images, not OCRed

