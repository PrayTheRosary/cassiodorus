# Call graph

Who calls whom in `src/cassiodorus`, as of 2fddc7a26b. It was drawn from a static parse of the source (474
resolved call edges) and pruned to the calls that carry the work. Data classes and logging are left out.

- **Solid arrows** are direct calls.
- **Dotted arrows** go through a toolkit slot: the stage calls whatever `tools.default_toolkit` put in
  `env.tools.<slot>`. The label names the slot, and the target is the default implementation.
- Every stage function is wrapped by `shared.core.run.stage`, which does its caching and network guard (bottom
  of the chart).

```mermaid
flowchart TD
  classDef entry fill:#e8eefc,stroke:#3b5bdb
  classDef stage fill:#fff4e0,stroke:#e8590c
  classDef ext fill:#f1f3f5,stroke:#868e96,stroke-dasharray:3 3

  %% ---------- entry points ----------
  main["cli.main"]:::entry --> cmdrun["cli._cmd_run"]:::entry
  main --> cmdbench["cli._cmd_bench"]:::entry
  main --> cmdcmp["cli._cmd_compare"]:::entry
  main --> cmdlines["cli._cmd_lines"]:::entry
  main --> cmdtrain["cli._cmd_train_tess"]:::entry
  cmdrun --> toolkit["tools.default_toolkit"]
  cmdrun --> resources["tools.open_resources"]
  cmdrun --> runp
  cmdbench --> runbench["bench.run_bench"]
  runbench --> findbooks["bench.find_books"]
  runbench --> benchbook["bench.bench_book"]
  runbench --> summarize["bench.summarize"]
  benchbook --> toolkit
  benchbook --> resources
  benchbook --> runp
  benchbook --> score["scoring.score_page"]
  cmdcmp --> compare["bench.compare_runs"]
  cmdlines --> buildlines["offline.training.lines.build_lines"]
  cmdtrain --> train["offline.training.tesseract_train.train"]

  %% ---------- the pipeline ----------
  runp["pipeline.run_pipeline"]:::entry --> ws["workspace.create_workspace"]
  runp --> s0["0 stages.ingest.extract_pages"]:::stage
  runp --> s1["1 stages.preprocess.clean_pages"]:::stage
  runp --> s2["2 stages.layout.find_regions"]:::stage
  runp --> s3["3 stages.recognize.read_text"]:::stage
  runp --> s4["4 stages.typography.rebuild_fonts"]:::stage
  runp --> s5["5 stages.structure.mark_structure"]:::stage
  runp --> s6["6 stages.assets.crop_images"]:::stage
  runp --> s7["7 stages.emit.write_outputs"]:::stage

  %% ---------- stage 0 ----------
  s0 -.->|"page_extractor"| extract["SourceExtractor.extract"]
  extract --> pdfpage["extract_pdf_page"] --> run0["sources._run"]
  extract --> djvupage["extract_djvu_page"] --> run0
  extract --> folder["folder_images"]
  pdfpage --> extracted["sources._extracted / image_dpi"]
  djvupage --> extracted
  run0 --> poppler[["pikepdf (in process) · pdfimages · pdftoppm · ddjvu · djvused"]]:::ext

  %% ---------- stage 1 ----------
  s1 --> mappages["shared.core.pages.map_pages"]
  s1 -.->|"preprocessor"| process["OpenCvPreprocessor.process"]
  process --> skew["estimate_skew"] & rotate["rotate"] & flatten["uneven / flatten"]
  process --> lheight["letter_height"] & sauvola["sauvola"] & wchanged["_write_if_changed"]

  %% ---------- stage 2 ----------
  s2 --> forbook["shared.engines.base.for_book"]
  s2 --> mappages
  s2 -.->|"layout: probe"| lprobe["TesseractLayout.probe"] --> probebook["probe.probe_book"]
  probebook --> ptext["_probe_text / _probe_confidence"]
  probebook --> identify["shared.text.language.identify"]
  probebook --> tscript["shared.text.scripts.text_script"]
  probebook --> bookmodel["book_model → pick_model"]
  probebook --> complete["complete_models → missing_letters, model_alphabet"]
  s2 -.->|"layout: analyze"| lanalyze["TesseractLayout.analyze"] --> pblocks["TesseractConfig.page_blocks"]
  lanalyze --> bmodels["book_models / book_script"]
  pblocks --> hocr["TesseractConfig.hocr"]
  ptext --> hocr
  pblocks --> parse["hocr.parse_hocr"]
  ptext --> parse
  hocr --> tess[["tesseract (cached hOCR)"]]:::ext

  %% ---------- stage 3 ----------
  s3 --> readers["stages.recognize.readers"] --> router["Router"]
  readers --> forbook
  s3 --> mappages
  s3 --> readpage["_read_page"] --> readregion["_read_region"]
  readregion --> rread["Router.read"]
  readregion --> fallback["_fall_back (image fallback)"]
  readregion --> lft["boundaries.label_from_text"]
  readregion --> misread["boundaries.misread_scripts"]
  readregion --> reread["boundaries.reread_words"] --> rreread["Router.reread"]
  readregion --> withwords["boundaries.with_words"]
  rread -.->|"recognizers"| trec["TesseractRecognizer.recognize"]
  rread -.->|"recognizers (second_reader=kraken)"| second["kraken.SecondReader.recognize"]
  rreread -.->|"recognizers"| treread["TesseractRecognizer.reread"]
  trec --> pblocks
  trec --> crop["TesseractConfig.read_crop"] --> hocr
  trec --> parse
  treread --> crop
  second --> trec
  second --> merge["kraken.merge_words → _plausibility"] --> lexicon["shared.text.lexicon.known / lexicon"]
  second --> kpool[["Kraken worker pool (GPU)"]]:::ext

  %% ---------- stage 4 ----------
  s4 --> readers
  s4 --> loop["stages.typography.loop.run_font_loop"]
  s4 --> inplace["_reread_in_place"] --> reread
  s4 -.->|"typography (glyphs, on by default)"| gparts["glyphs.glyph_parts"]
  loop -.->|"labeler"| assign["OneStyle.assign"]
  loop -.->|"glyphs"| refine["ShapeClusterer.refine"]
  loop -.->|"fonts"| build["PlaceholderFonts.build"]
  loop -.->|"comparer"| cmpfit["ClusterFit.compare"]
  loop -.->|"corrector"| correct["NeighbourCorrector.correct"]
  refine --> cuts["_initial_cuts / _recut / _measure / _prototypes"]
  correct --> nbrs["_asked / _neighbours / _worth_changing"] --> lexicon

  %% ---------- stage 5 ----------
  s5 -.->|"structure"| furn["FurnitureRules.analyze"]
  furn --> booktop["book_top"] & caps["_capital_headers"]
  furn --> markf["mark_furniture"]
  markf --> flines["_furniture_lines"] & mnums["_margin_numbers"] & splitln["_split_line_numbers"]

  %% ---------- stage 6 ----------
  s6 --> cropregion["_crop_region"]
  cropregion -.->|"cropper (empty by default)"| cropper["cropper.crop"]

  %% ---------- stage 7 ----------
  s7 --> latex["latex_page.book_to_latex"] --> lpage["_page → _line → _word_tex"] --> runs["stages.emit.runs.style_runs"]
  s7 --> alto["alto.page_to_alto"] --> aregion["_region → _line"] --> runs
  s7 --> report["report.build_report"]

  %% ---------- the decorator around every stage ----------
  deco["shared.core.run.stage (decorator)"]
  deco --> fp["fingerprint.stage_code"]
  deco --> guard["netguard.no_network"]
  deco --> dump["serialize.dump_book"]
```

## Reading notes

- **Order.** `run_pipeline` calls the eight stages one after another, each on the previous stage's
  `BookRef`. `shared.core.run.stage` skips a stage whose cached output has the same key: profile, the stage's
  code closure (`fingerprint.stage_code`), its tools with their setup and models (`identity`), and the
  settings it reads.
- **Page workers.** Stages 1, 2 and 3 call their per-page work through `shared.core.pages.map_pages`, which
  runs `--workers` pages at once.
- **Shared hOCR.** Tesseract output is cached beside each image. The probe (stage 2), layout analysis
  (stage 2) and recognition (stage 3) all reach `TesseractConfig.hocr`, so a page is read once per model
  and psm.
- **Kraken engine.** With `stages.recognize.engine=kraken`, the layout slot holds `KrakenLayout` (its `probe`
  still calls `probe.probe_book`) and the recognizers are `KrakenRecognizer`. Otherwise the shape of
  the chart is the same.
- **Empty slots.** The script tagger and judge slots are empty by default. The typography slot
  is filled by default (`typography.glyphs`, on unless set to 0); with `typography.glyphs=0` and fonts
  off, stage 4 flags "typography skipped" and returns. With fonts on, `FontWordCheck` runs after the last pass
  (`typography.check`, on unless set to 0).
