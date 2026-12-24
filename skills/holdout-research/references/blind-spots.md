# Holdout Blind Spots and Sources

Target **general categories** that stress OCR, layout, color handling, typography, and ingest — especially ones underrepresented in `corpus/milestone1.csv` and `corpus/variety.csv`.

## Priority failure modes

- **Scan and PDF structure:** MRC/layered PDFs (low-res color background + high-res foreground), mixed vector/raster PDFs, phone/camera photographs under uneven lighting, curved gutters, heavy show-through/bleed-through, lossy JPEG compression artifacts.
- **Color and decoration:** Two-color liturgical printing (red rubrics and drop caps), multi-ink titles, woodcut borders, corner ornaments, hollow/ornamental initials, chant or music staves mixed with text.
- **Hard page layouts:** Unruled multi-column pages, side notes/marginalia, continuing footnotes without marks, captions placed beside text, dense ruled and unruled tables, small-print dictionaries/gazetteers, newspapers with large display mastheads.
- **Typography and orthography:** Church Latin (`ǽ`, `œ`, `℣`, `℟`, acute stress marks), pre-1850 print (blackletter, ligatures, long `ſ`, old contractions), italic-heavy passages, mixed scripts/languages on the same page, phonetic/IPA-like dictionary notation.
- **Underrepresented languages:** Latin-script languages with diacritics (`vi`, `ro`, `pl`, `cs`, `hu`, `ca`, `pt`), regional/dialect dictionaries, and non-Latin scripts (`el`, `uk`, `ru`, `he`) when checking script selection.

## Sources to diversify beyond DTA and main Wikisource

Always verify US public-domain status (`year <= 1930`) and record the source license in `notes`:

- **Internet Archive** (`archive.org`) — wide variety of library scanners, MRC PDFs, liturgical books, 19th-century periodicals.
- **Gallica (BnF)** — French, Latin, and regional scans with varied paper tone and typography.
- **MDZ / Bavarian State Library** — German, Latin, Fraktur, early modern, and liturgical editions.
- **e-rara.ch** — Swiss early printed books, scientific/mathematical works, Multilingual texts.
- **HathiTrust (public domain)** & **Biodiversity Heritage Library (BHL)** — plates, captions, tables, scientific typesetting.
- **Smaller Wikisource editions** (`la`, `es`, `it`, `pt`, `ca`, `ro`, `pl`, `da`, `sv`, `nl`, `vi`, `uk`, `el`) — proofread gold text from diverse printers.
- **Sacred Texts / Corpus Corporum / EarlyPrint / Project Gutenberg scans** — only when linked to the original page scan and verified public domain.
