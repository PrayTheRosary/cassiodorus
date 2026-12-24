# Stage 7: Structure

`stages/structure/page_furniture.py` marks page furniture so it is kept out of the running text. Lines are first grouped
into rows. A short row set off above the text near where the book's pages usually begin is marked as
either:

- a **page number**, when it is a number;
- a **running header**, when it holds a page number at one end or between dictionary guide words,
  or when it is in capitals in a book where at least 30% of pages begin with a short line in
  capitals.

At most two rows at the top and two at the bottom are considered. Numbers standing alone in the margin
beside the text are verse or line numbers. A mark on the paper read as a line (signs only, or one or two letters read
with less than 0.6) counts for nothing at the top: between a header and the text it filled the gap that sets the header
off, and three dev pages had theirs in the text.

A header whose page number was misread ("72" as "n") reads like any short line, and a dictionary's guide words carry no
number at all. The book shows where its headers stand: when at least 30% of the pages with a header, and three, have it
at the height of this page's top row, and the row is set off from the text, it is a header whatever was read there. This
begins after the first page with a header, since title pages stand before it. A header read in pieces is one when any
piece reads like one.

At the bottom, a short row set off below the text is a page number, a catchword (one word) or a **signature mark**, and
the last only when it is written like one: it ends in a sheet number of at most three digits ("Krafft, Lehrb. d. Landw.
III. 11") and does not begin like a note, or it is at most four characters long ("B 2"). What ends in the lowest 3% of
the scan is a label of the library or of who made the scan, and stays out of the text too (of these rows on dev, the
printed ones end above 96% of the height and the labels below 97%). Above such a label, or a longer one, only a page
number is looked for. Anything else is text: the last words of a paragraph,
a note, the date under a foreword.

**Repeated lines** (`stages/structure/repeated_lines.py`), such as the signature "Pars Hiemalis. 27*", were printed
from standing type. Few letters decide a line's font, so on some pages they decided wrongly: in a breviary of 1888
this one was in the small roman on 79 pages, in the bold on 22 and in two other sizes on 9. Where five pages or more
have the same longer words at the same height, and 60% of them agree, all get the font that most have.

**Order.** Layout sometimes reads a block before one that stands above it in the same column. `stages/structure/reading_order.py`
puts such blocks right: of two blocks about equally wide and over each other, the upper one comes first. Blocks side by
side keep layout's order, and so does a block across two columns: moving those spoiled a newspaper (0.87% → 4.49%). Two
dev pages and four of the new books' changed, no book got worse (dev 3.453% → 3.447%, Marinetti 1.38% → 0.61%).
Before that, lines that layout tore in two are made whole (`join_split_lines`): a block of one line that stands inside
another block, level with exactly one of its lines, about as high, and at most two line heights beside it. Left alone,
the piece is read before or after the whole column. A side note stands outside the column, a table's figures farther off. Nothing is joined across a printed upright rule.
A block that another one of its column stands between is cut apart too: layout made one block of the first lines of a
page of Krafft and a speck at its foot, and read it last.

**Columns that go on past a figure** (`stages/structure/interrupted_columns.py`). Layout reads a page in columns by sections: where a
figure or a heading cuts one column, first what stands above it in all columns, then what stands below. Often the text of
each column just goes on below ("...eine der beiden Teile ein-", figure, "treten muß"). The text says which it is: each
joint of two blocks is scored (a hyphen before the rest of a word that the word lists know +3, before another small
letter +1, before a capital -2; a small letter after an unfinished sentence +1, after a full stop -1), and two sections
are read as one, column by column, when that scores at least 2 higher. Tuned on training pages. Of 1,911 training pages
it changes 6: four got better (11,584 → 781 errors: Röll, a Polish encyclopedia, a newspaper), none worse. It changes none
of the 937 dev pages.

Numbers under each other can also belong to the text: the page numbers of a table of contents, the figures of a table.
Line numbers count lines, so they never stand on neighbouring rows, nor rise faster than the lines between them. A
column of three or more numbers that mostly does either is text, and each number goes into the row it is printed on
(layout often reads such a column as blocks of its own). The distance between rows is taken inside each block, since the
rows of two columns may lie between each other. A contents page of the Fraktur book Krafft
had lost all of its 82 page numbers this way. On dev four books got better and none worse; verse numbers stay out.
A line across a printed rule is no neighbor: in the index of the 1888 Breviary the next column begins nearer to the page
numbers than the entries they belong to end, and they were set into it, over the rule.

`stages/structure/side_notes.py` finds **side notes**: narrow regions of letters that stand clear of the text column,
level with it. They are typed as marginalia and read just before the paragraph they stand beside. Layout had put them
after all of the page's text; on dev an Italian book of statutes went from 9.41% to 2.70% CER, and the core from
3.886% to 3.798%. On photographed pages whose lines layout tears apart, a torn-off half of a line can pass for one (the
Vietnamese dev book: 16.1% → 16.4%).

Paragraphs, headings, footnote links and line-end hyphens are not yet analyzed as structure.
