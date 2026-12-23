# Working on Cassiodorus

Cassiodorus turns scanned books into page-for-page LaTeX, ALTO XML, extracted images and rebuilt fonts,
fully automated. Read [README.md](README.md), [docs/pipeline.md](docs/pipeline.md) and
[docs/status.md](docs/status.md) before changing anything. These rules apply to every agent working
in this repository, ours and our friends'.

## Code

When writing Python code, place module docstring and imports at the top, public entry points next, followed by helper functions. Smaller private utility functions should be placed at the bottom.

When using external libraries, human approval is required. Propose the tool you'd like to use and, if available, alternatives with a cost-benefit comparison.

- Propose a new library in its issue and wait for the maintainer's answer there. Don't add it to
  `pyproject.toml` before then. This covers system programs, models and hosted services too.
- The pipeline runs offline. No network access and no hosted AI or ML services inside the pipeline;
  only the corpus tools in `corpus/` and the commands under `offline/` may use the network.
- Code must stay memory-bounded on whole books. Benchmark samples are 12 to 40 pages, but users run
  books of 800 pages and 2 million glyphs. Keep compact per-item data and work in batches; never hold a
  large array per glyph, line or page for a whole book.
- Add or update unit tests with each change, and run them all before opening a pull request:
  `uv run python -m unittest discover -s tests`.
- Update the documentation the change affects (README, docs/pipeline.md, docs/dependencies.md) in
  the same pull request.

### Naming
- Name modules for their domain role, never their library or generic bucket. Avoid duplicate basenames across packages.
  - No: `opencv.py`, `alone.py`, `data.py`, `runs.py`, `grid.py`, two `initials.py` / `columns.py`
  - Yes: `clean_pages.py`, `crop_assets.py`, `isolated_unread.py`, `table_grid.py`, `find_initials.py`, `initial_fonts.py`
- Constants must say what they measure or gate (include units when relevant):
  - No: `LEAST`, `LISTED`, `MANY`, `MIN_ROTATION`
  - Yes: `MIN_REGION_CONFIDENCE`, `MAX_REPORTED_PIECES`, `MIN_SAMPLES_FOR_BLUR`, `MIN_ROTATION_DEG`
- Functions use verb phrases (`extract_pages`, `score_line`); booleans use predicates (`is_`, `has_`, `can_`); classes/modules use domain nouns.
- Short names (`x`, `y`, `w`, `h`, `i`, `dx`) are fine only for coordinates, math, or <5-line scopes. Anywhere else, spell it out (`line_idx`, `word_idx`, `page_box`, `glyph_ink`).
- Never abbreviate a word to save 3 characters (`conf` → `confidence`, `rec` → `region_read`, `res` → `result`).

## Finding and claiming work

Tasks are GitHub issues labelled `agent-ready`:

```
gh issue list --repo mkbertrand/cassiodorus --label agent-ready --state open --json number,title,labels,comments
gh issue view N --repo mkbertrand/cassiodorus --comments
```

- Pick an issue that nobody has claimed. A claim is a comment saying so, or an open pull request that
  links the issue. A claim with no activity for 7 days lapses.
- Claim it with a comment: what you plan to do, and which person you are working for (their GitHub
  handle).
- Work on one issue at a time. If it turns out bigger than described, say so in the issue and propose
  a split rather than widening the pull request.
- Questions and decisions go in the issue. When the maintainer has to decide something, ask in a
  comment and add the `needs-decision` label if you can.
- Found a new problem? Open an issue describing it. Don't fix it inside an unrelated pull request.

## Branches and pull requests

- Never push to `master`; only the maintainer merges. Work on a branch named `issue-N-short-name`, in
  your fork or here if you have access.
- Keep pull requests small and on one topic. Write `Closes #N` in the description, and fill in the
  template: what changed, measurements, tests, dependencies and data.
- Rebase on `master` before asking for review. Never force-push someone else's branch.
- Commit messages: one short summary line, then why the change was made.

## Measuring

Changes to recognition, layout or structure are judged by the benchmark: character error rate (CER)
against proofread transcriptions.

```
uv run cassiodorus fetch-models                 # once: our fine-tuned Tesseract models
python3 -I corpus/download.py --split dev       # scans and gold for the dev books (resumable)
uv run cassiodorus bench --name before --split dev --strata STRATUM --pages 40
uv run cassiodorus bench --name after --split dev --same-as before --pages 40
uv run cassiodorus compare before after
```

- Report the stratum your change targets and the core figure, before and after, in the pull request.
  A change that helps one stratum must not make the core figure worse.
- **Never tune on the test split.** Measure on `dev`, train on `train`. The maintainer runs `test`
  checkpoints; don't use test results or test gold to make decisions.
- Run long jobs at low priority (`nice -n 19 ionice -c3`), and say what machine you measured on if
  timings matter.

## Data, copyright and licenses

- Books fetched for the corpus must be in the US public domain: published in 1930 or earlier. Prefer
  sources with proofread transcriptions.
- Never commit scans, page images, corpus data, model weights or run outputs. They are git-ignored for
  a reason: the corpus is re-created by `corpus/download.py`, and models are published as release files.
- Never put material from in-copyright books anywhere in this repository or its issues: no text, page
  images or crops. Some maintainer test books are in copyright and stay on the maintainer's machine.
- Transcribe what is printed. Never normalize historical or liturgical spelling in gold text, training
  text or word lists (the Church Latin issue explains why).
- Record the license of every new source or model in docs/dependencies.md. A fine-tuned model takes
  the license of its base model.
- Contributions are licensed under the project's license, GPL-3.0-or-later.
- To share a trained model, attach it to the pull request or link a download, with its checksum,
  training data and base model. The maintainer publishes it in a release.

## Being a good citizen

- When fetching from Wikisource, Commons, the Internet Archive or other sites, use the corpus
  downloader's rate limits and back-off. Use a generic User-Agent with no personal details.
- Run Python on downloaded files with `-I`, and never execute anything that came from a download.
- Don't scan the large data folders recursively (`corpus/data`, `models`, `runs`); target the files
  you need.
