# Stage 0: Ingest

`stages/ingest/page_sources.py` turns the source into one master image per page, at the scan's own resolution, in
color if it has any. pikepdf opens a PDF once and reads what every page draws (`stages/ingest/scan_layers.py`);
Poppler's programs then decode or draw the pages, several at once.

- **A page that is one image** (at least 500 pixels wide) is copied out unchanged by `pdfimages`. A library's stamp
  over it, up to 60 characters of drawn text such as a web address, is left behind.
- **A scan in layers** is drawn by `pdftoppm` at the resolution of its finest layer, so that every pixel of the print
  comes out in its place. The Internet Archive's PDFs lay the print, a mask of 300 dpi or more, over a coarse
  picture of the paper. Only layers that cover a tenth of the page count: the small logos that some libraries add
  have resolutions of their own.
- **A page made on a computer** (drawn text, no scan behind it finer than 1200 pixels across) is drawn at 400 dpi.

**Letters that share a picture** (`stages/ingest/reused_letters.py`). JBIG2, which many scanned PDFs use for the print, can
store one picture for all marks that look alike. Then a "c" may be shown by the picture of an "e", and nothing in the
page's ink tells. archive.org's PDF of the 1888 Breviary shows 2.4 million marks with 436,000 pictures: "Eccl. Doct."
is "Eeel. Doet." there, and the red is a coarse, pale layer. Ingest counts both and warns when there are two marks or more
for each picture; of 93 PDFs in the corpus, 31 were looked at and 8 are so. What helps is the source: archive.org
keeps the page photographs beside the PDF (`…_jp2.zip`, "Single Page Processed JP2 ZIP"). Unpack them and give the
folder to `cassiodorus run`.

DjVu pages are decoded with `ddjvu`, and each page's resolution comes from its own INFO chunk
(`djvused`). A folder of images is taken in name order.

A page whose description is damaged does not stop the book. An operator without what it needs is passed over, and a page
that cannot be examined at all is drawn at 400 dpi. Poppler may leave out whatever follows such an operator, so the run
warns with the page's number.
