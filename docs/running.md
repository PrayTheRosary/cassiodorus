# Running, caching and profiles

`cassiodorus run SOURCE --work DIR` creates a working folder:

```
DIR/
  source.pdf | source.djvu | source/   the input, never modified
  pages/0000/                          master.*, gray.png, bilevel.png, cached Tesseract hOCR
  stages/NN-name/book.json             the document model after stage NN (compact JSON)
  stages/NN-name/manifest.json         what the stage ran on
  run.log                              what every run did, with times and peak memory, and how it ended
  out/alto, out/latex (with its fonts), out/text, out/images, out/tables, out/report
```

A work folder holds one source. The same file or folder, or an identical copy, resumes the run; another source is
refused with exit code 2, since the cached stages belong to the first. A folder of page images may change its contents
between runs.

The code under `src/cassiodorus/` is grouped by folder:

```
cli.py, pipeline.py, toolkit.py   the command line, the stages in order, the tools each stage is given
shared/                         model (the book), core (runs, cache, settings), text, engines (Tesseract,
                                Kraken): any stage may use them
stages/                         one package per stage: ingest, preprocess, layout, first_read,
                                special_blocks, complete_read, font_loop, structure, assets, emit
offline/                        evaluation (benchmarks, gold text, scoring) and training: run from the
                                command line, never by the pipeline
```

Stage packages are not numbered: `pipeline.STAGES` holds the order, and `tests/test_imports.py` checks
that the stage packages are listed in that order. Packages import each other by absolute name
(`from cassiodorus.shared.model import Book`), so each import shows which group it reaches into.

Each stage is a function in its package's `<package>_stage.py`, and `pipeline.py` calls them in order, each on
the previous one's result. The `@stage` decorator (`shared/core/stage_runner.py`) handles the rest: the cache, the
`--from`/`--to` range, the network guard, timing and logs. A stage never changes the book it is given;
it returns a new one, built with `dataclasses.replace`. Its tools keep no state between calls: the book
probe's decisions travel in the book (`Book.decisions`), and a stage binds the readers to them before
reading.

A stage is skipped when its manifest shows the same input (the previous stage's `book.json`, and the files that earlier
stages left beside theirs for it) and the same key. The key holds the stage's version, the profile's values, the code the stage can run, its tools
and the settings sections it reads.

- **Code** (`shared/core/code_fingerprint.py`): the modules of its own package, those its tools come from, and
  every module these import. Comments and docstrings do not count. So editing the LaTeX writer reruns
  stage 9 only, and editing `toolkit.py`, the command line or the runner reruns nothing by itself.
- **Tools** (`shared/core/tool_identity.py`): the name and every setting of each tool, the contents of the
  model files it may read, so a model trained again under the same name is read with, and Tesseract's version.

A preprocessing setting reruns stage 1, then the later stages only if the pages came out different.
A stage package imports only shared packages and earlier stages' packages, and `pipeline.py` and
`toolkit.py` never import an offline package; `tests/test_imports.py` keeps it so. A cached stage's output is not loaded, only hashed: a run that resumes at stage 9 of the
Missale does not read its 684 MB stage-3 book. Tesseract's hOCR is cached per page image, model
and page-segmentation mode, so a rerun that changes only later stages does not read again; a cached read is
used only while newer than its page image and its model files, and only by the version of Tesseract that made it (its
first lines name it). Page
images are rewritten only when their bytes change, so even a rerun of preprocessing keeps those reads.

Stages 1-5 work on several pages at once (`--workers`, default: the CPUs the process may use, less
two). They use threads, since Tesseract and OpenCV do their work outside Python. Tesseract runs in
process through tesserocr: each thread keeps up to two models loaded between pages (one thread each for
OpenMP inside Tesseract), and its hOCR is byte for byte what the `tesseract` program writes, so earlier
cached reads stay valid. Each page's flags
are collected and added in page order, so the output is the same with one worker or many. `-v` logs
each stage, the book probe's decision and page progress with an estimate of the time left; `-vv`
also logs every Tesseract call and flag. The benchmark runs books in parallel instead, one page at a
time within each book, and gives each worker its share of the CPUs for numerical threads.

Profiles (`cassiodorus profiles`) decide which backends may run and how cautious the pipeline is:

| Profile | Backends | Retry on next backend below | Keep as image below | Font-loop passes |
| --- | --- | --- | --- | --- |
| `local` | local only, network blocked | 0.90 | 0.60 | up to 5 |

`local` is the only profile: no remote backend is approved. Under `local`, every stage runs inside a
network guard.

A stage imports the tools it always uses and reads their settings itself. Only what a run chooses among several goes
through a slot of the `Toolkit`, which `toolkit.build_default_toolkit` fills: the layout analyzer and the
recognizers (Tesseract or Kraken), the second reader, and the font loop's parts. Variants for experiments are passed
as settings, by section (`--set section.key=value` on `run` and `bench`; `shared/core/run_settings.py` lists them):
for example `preprocess.enabled=0` (the scans are used as they are), `structure.enabled=0` (the text stays in the
regions and the order it was read in), `complete_read.second_reader=kraken`, `first_read.engine=kraken`,
`preprocess.target_letter=28` or `tesseract.models=script`. The older flat names (`second_reader=kraken`) still
work; unknown names are refused. Kraken's worker processes belong to a run: `toolkit.open_resources()` starts them
on first use and stops them when the run ends.

## Many books (`cassiodorus batch FOLDER --out DIR`)

`batch.py` runs every PDF, DjVu file and folder of page images under a folder, one after another, each as a
`cassiodorus run --keep outputs` in a process of its own, stopped after `--timeout` seconds (default one day). A book that
crashes a tool or never ends costs that book only. Each book's result is one line of `DIR/results.jsonl`, written as
soon as it ends: its status, wall and CPU seconds, peak memory, pages, flags and output sizes, and the end of its
output when it did not finish.

- The status is `ok`; `incomplete` (finished, but the ink check found print missing); `blocked`; `memory` (stopped by the
  memory guard, which watches each book's process and not the batch); `failed`; or `timeout`.
- Books with a result are skipped, so the same command resumes an interrupted batch. `--retry` also runs those again
  that did not finish; a book's last line counts.
- Images beside PDF or DjVu files (a cover) are not taken for a book. That is logged, as is a folder that cannot be read.
- It ends with a summary: counts by status, seconds per page, sizes, and the failures grouped by their last line of output.

`cassiodorus run --keep outputs` deletes what the run made once the last stage has run, except `out/`, the logs and the
files outside `out/` that the LaTeX and ALTO files name: `gray.png`, to which ALTO's positions refer. The book can then be
neither resumed nor typeset with `cassiodorus typeset`; `lualatex book.tex` still works. It is refused when the source lies
inside the work folder, or when `pages/` or `stages/` were there before the first run.

## Whole books

Books of 800 pages and two million glyphs must run on a desktop. Every command watches the memory left and stops itself
(exit 75, finished stages kept) when it falls under a tenth of the RAM or 2 GiB (`shared/core/memory_guard.py`). Stage code
therefore keeps compact data per item and works in batches ([AGENTS.md](../AGENTS.md)).

The Missale of 1852 (825 pages) takes about an hour and a half and 9 GB at most with 8 workers. The second reading is the slowest
step, 2 to 3 s a page on a graphics card; its answers are kept per page and used again where the page image and the lines
are the same.
