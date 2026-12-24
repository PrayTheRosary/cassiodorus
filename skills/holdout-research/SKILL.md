---
name: holdout-research
description: Use when finding sealed holdout books for cassiodorus.
---

# Holdout Book Research

Find **15–20 diverse, US public-domain (`year <= 1930`) books** to test `cassiodorus` against overfitting and to identify further room for pipeline improvement.

## Output location (always outside the repo)

Write outputs to a sealed folder **outside** the `cassiodorus` repository (default: `~/cassiodorus-holdout/`):
- `candidates-YYYY-MM-DD.csv` — exact 17-column schema from `templates/candidates-header.csv`
- `notes-YYYY-MM-DD.md` — short human-review table copied from `templates/notes-template.md`

Never modify `corpus/*.csv`, never commit holdout candidate lists or scans into `cassiodorus`, and never send the chosen holdout books to a coding agent.

## Workflow

1. **Read current coverage (read-only):** Scan `corpus/milestone1.csv`, `corpus/variety.csv`, `corpus/samples-latin.csv`, and `corpus/excluded.csv` only to avoid duplicates and spot underrepresented sources, languages, and formats.
2. **Pick blind spots:** Read `references/blind-spots.md` and aim for breadth across **at least 4–5 distinct failure modes** and **multiple scan pipelines** (not just more clean Wikisource/DTA novels). If the maintainer gave a one-off focus note, prioritize that.
3. **Search politely (metadata only):**
   - Query catalogs/APIs/search results only — **never** bulk-download PDFs or DjVus during research.
   - Respect site rate limits and back-off (Wikisource returns HTTP 429 often). Use a generic User-Agent with no personal details.
   - Prefer entries with proofread transcriptions (`gold` or `gold-B`), and still include a few unannotated liturgical/hard-layout scans (`tier` empty, noted in `notes`) for visual QA and ink-conservation checks.
4. **Verify every candidate:**
   - Publication year is **1930 or earlier** (US public domain) and source/license is recorded in `notes`.
   - `url` (and `scan_url` when separate) are direct, working `http(s)://` links.
   - `split` is `test`.
   - `notes` states the printer/origin, layout features, PDF structure if known (e.g., MRC layered PDF vs. single-image scan), and **what blind spot it tests**.
5. **Validate deterministically:** Run the validator script before handing the list to the maintainer:
   ```bash
   python3 skills/holdout-research/scripts/validate_candidates.py \
     ~/cassiodorus-holdout/candidates-YYYY-MM-DD.csv \
     --corpus corpus
   ```
   Fix any errors it reports until exit code is `0`.
6. **Hand off for review:** Present the summary table from `notes-YYYY-MM-DD.md` so the maintainer can approve or drop rows in ~2 minutes. Do **not** run `corpus/download.py` automatically.

## Hard rules

- Never include books published after 1930 or in-copyright scans.
- Never download or execute files from candidate sources during discovery.
- Never leak specific holdout titles, URLs, or page-level test results into `cassiodorus` issues, PRs, or coding-agent prompts.
