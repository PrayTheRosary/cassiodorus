# Stage 4: Tables

Code: `special_blocks/table_grid.py`, `special_blocks/level_ruled_tables.py`, `special_blocks/broken_level_rules.py`,
`special_blocks/table_reading.py`. On by default; `--set special_blocks.tables=0` turns it off.

Tesseract takes a table's rows for lines and its columns for spaces: figures alone in their column are lost, signs stand
with the wrong number, a rule is a letter. So tables are found on the page, and each entry is read by itself.

**Finding them.** A table shows itself in one of three ways. By its upright rules: two or more upright lines side by
side that a level rule meets; stems of figures under each other look like a broken line, but show less ink along their
length, and stems of letters stand in words. By its numbers: three or more rows with two numbers or more, or with a
number after other entries, whose print leaves the same upright strips empty. In both, the entries of most columns must
begin, end or have their middles in line, and few words may reach across. Without rules, most entries after the first
column must be figures, or all of one column. Its rows are its rows of print, without the crumbs of a thin level rule
between two groups of rows, which is drawn whole (`broken_level_rules.py`). The crumbs are a row of their own, or stand in
the row next to them, over or under all of its letters: in the breviary's Easter tables 13 such rows were read as
signs without sense. Crumbs over less than 70% of the width show a rule no longer than they are. Where tails and tops of a column's lines touch,
the rows are parted where the ink shows a valley between them (`stacked_rows.py`), and never two lines of one column joined:
a line of the breviary's note beside February was lost so. Print that covers two rows of the other columns makes no row:
"1879" and "1880" touch in the Missale's table of years, in type so small that both together are no taller than a line of
the text, and 1879 was read as 1880. A line of large type, such as a month's name, is one row, however tall: some height is
in nearly all of its letters. A word that no row holds makes one. What stands above is the head, with a first
row that has a number but nothing in the first column ("2.5 cm.").

Rows may overlap where a table is set unevenly, as in the Missale's calendar. All letters of a word go to one row, the
nearest, and dots and accents go with the letter beside them. On 19 pages of tables in both books 459 letters had been in
two rows and 131 in none; now 6 are in none. Letters of two rows that touch, such as a "p" and the "l" under it, are one
piece of ink: it is cut where it is thinnest between the rows (69 times on those pages), or one of them would lose its
letter.

A page set in columns of running text is searched column by column, so that a table in one of them does not take in the
text beside it; a table whose rules cross the space between them is looked for on the whole page. An index has no running
text to tell its columns by, only the rule between them: where the lines on each side of one have words and numbers of
their own, no table without rules reaches across. (Lines of a breviary's index were set twice, one over the other, in
tables that overlapped, and others were lost.) The sides of a frame
around the page are no rules of a table, and two tables side by side under one rule, such as the months of a calendar, are
two. Lists of a label and a value, with or without leaders, stay lines of text.

The third way is by its level rules (`level_ruled_tables.py`): one above a head a few lines high, one under it, and one
of the same length at the foot. A breviary's Easter tables of 1888 have upright rules of which the scan kept a third, and
its calendar has columns of feasts beside those of numbers. Between such rules at least four columns must be parted by
strips in which at most 3% of the rows print, and a strip must be wide or have an upright rule in it, or a day and its
month ("4 Febr.") would be two columns. An upright rule is drawn whole from a quarter of its length on. A table goes on
over a rule between two groups of rows, but not over a title. Where the columns come twice, as in a calendar with
two months beside each other, a table found in either way is two; with four columns or more each, one of the two may lack a
rule that the other shows. Where two ways find a table in one place, the one
that found upright rules is taken, or else the one with more columns. In
the breviary this finds the calendar's six pages as two tables each and both Easter tables; on the dev pages nothing
changes.

On 937 dev pages it finds 14 tables on 10 pages, in two books, and nothing that is none. The rules were made on
these pages, so they do not confirm them: of the tables in 18 other books it finds one and misses at least six.

**Reading them.** Each piece of print goes to the entry it stands in. Dashes, plus signs, ditto marks and leaders' dots
are known by their shape. Any other entry is cut out on white paper and read three or four times (as a line, as a word,
by the Latin model, a single letter as such); what most readings say is taken. A lone dot with less than 65% of the ink of
the table's usual full stop is a speck of dirt and no leader. Full stops alone before a number are
crumbs of the rule beside it and go. The few figures with another decimal
mark than the rest of the table get the table's. The head is cut where its rules run, so a heading may stand over
several columns, in several lines, or be printed sideways, upwards or downwards (it is read level and turned both ways). A rule
that leans or bends is taken out band by band where it runs, not with its whole box: beside one that leaned by 14 pixels
45 entries of a page had lost a full stop or part of a letter. Print of the head that nothing held is read later and
joins the heading it stands in, never one across a rule. Then the second reading sees the
entries as it does lines: signs known by their shape stay, and words beyond the entry's print go. The check for print
that nothing holds, below, leaves entries alone: it read the end of a rule beside "15" as "115".

Ten of the tables were copied by hand (437 entries beside the names in the first column). All of their numbers are read
right. What is wrong is μ, 14 times, read as "u" or another letter, and a brace read as "D". Whole and in their row, by a
measure that knows no columns, are 95% of the entries; without tables 88%, and before the second reading 71%.

**Columns of letters** (`complete_read/letter_columns.py`). A calendar has a column of the week's letters, one to a row, and
both readers take a "g" that stands alone for an "8" or a "B". In a column where most entries are one letter, an "8" that
hangs below its row's baseline by a tenth of its height or more is a "g": all 31 of them did on 37 pages of the breviary,
and two of those in other columns. Where at least half of a column's neighbours follow each other in the week, a letter
goes by the ones above and below it, but only from what is taken for it: "c" and "e" for each other, "8", "B" and "p"
for "g". That put 37 more right; the "c" and "e" were wrong in the PDF itself ([ingest.md](ingest.md)).

**In the document model** a table is a region with lines, and a `Table`: the edges of its columns and rows and, for each
entry, its row, its column, how many it spans, and its lines. The rules stay the page's. Stage 7 leaves tables whole:
their figures are no page or line numbers. ALTO has a `ComposedBlock` of type `table`, with a block for each entry named
after its row and column. For LaTeX see [emit.md](emit.md).
