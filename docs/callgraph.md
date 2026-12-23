# Call graph

Who calls whom in `src/cassiodorus`, as of cab7f71a44 (2026-12-22). It was drawn from a static parse of the source and
pruned to the calls that carry the work. Data classes and logging are left out.

- **Solid arrows** are direct calls.
- **Dotted arrows** go through a toolkit slot: the stage calls whatever `toolkit.default_toolkit` put in
  `env.tools.<slot>`. The label names the slot, and the target is the default implementation.
- Every stage function is wrapped by `shared.core.stage_runner.stage`, which does its caching and network guard (bottom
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
  main --> cmdconf["cli._cmd_confusions"]:::entry --> learn["offline.training.count_confusions.learn"]
  main --> cmdfetch["cli._cmd_fetch_models"]:::entry --> fetch["offline.release.fetch_models.fetch_models"]
  cmdrun --> toolkit["toolkit.default_toolkit"]
  cmdrun --> resources["toolkit.open_resources"]
  cmdrun --> runp
  cmdbench --> runbench["bench.run_bench"]
  runbench --> findbooks["bench.find_books"]
  runbench --> benchbook["bench.bench_book"]
  runbench --> summarize["bench.summarize"]
  benchbook --> sample["bench.run_sample"]
  sample --> toolkit
  sample --> resources
  sample --> runp
  benchbook --> score["scoring.score_page"]
  cmdcmp --> compare["bench.compare_runs"]
  cmdlines --> buildlines["offline.training.training_lines.build_lines"]
  cmdtrain --> train["offline.training.train_tesseract.train"]

  %% ---------- the pipeline ----------
  runp["pipeline.run_pipeline"]:::entry --> ws["workspace.create_workspace"]
  runp --> s0["0 stages.ingest.extract_pages"]:::stage
  runp --> s1["1 stages.preprocess.clean_pages"]:::stage
  runp --> s2["2 stages.layout.find_regions"]:::stage
  runp --> s3["3 stages.first_read.read_text"]:::stage
  runp --> s4["4 stages.font_loop.rebuild_fonts"]:::stage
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
  s1 --> mappages["shared.core.page_workers.map_pages"]
  s1 --> soundres["resolution.sound_resolutions → estimate_dpi"]
  s1 -.->|"preprocessor"| process["OpenCvPreprocessor.process"]
  process --> clearing["clear_label / clear_bed / clear_facing_page / clear_edges"]
  process --> flatten["uneven / flatten"]
  process --> skew["estimate_skew / estimate_lean / estimate_curl"] & rotate["straighten"]
  process --> lheight["letter_height"] & sauvola["sauvola"] & wchanged["_write_if_changed"]

  %% ---------- stage 2 ----------
  s2 --> forbook["shared.engines.engine_interfaces.for_book"]
  s2 --> mappages
  s2 -.->|"layout: probe"| lprobe["TesseractLayout.probe"] --> probebook["probe.probe_book"]
  probebook --> ptext["_probe_text / _probe_confidence"]
  probebook --> identify["shared.text.language_identification.identify"]
  probebook --> tscript["shared.text.writing_systems.text_script"]
  probebook --> bookmodel["book_model → pick_model"]
  probebook --> complete["complete_models → missing_letters, model_alphabet"]
  s2 -.->|"layout: analyze"| lanalyze["TesseractLayout.analyze"] --> pblocks["TesseractConfig.page_blocks"]
  lanalyze --> bmodels["book_models / book_script"]
  pblocks --> parts["_parts → columns.page_parts"] & unread["_unread → unread.unread_areas"]
  pblocks --> beside["_beside → captions.captions_beside"]
  pblocks --> hocr["TesseractConfig.hocr"]
  ptext --> hocr
  pblocks --> parse["hocr.parse_hocr"]
  ptext --> parse
  hocr --> tess[["tesseract (cached hOCR)"]]:::ext

  %% ---------- stage 3 ----------
  s3 --> readers["stages.first_read.readers"] --> router["Router"]
  readers --> forbook
  s3 --> mappages
  s3 --> readpage["_read_page"] --> readregion["_read_region"]
  s3 --> tables["_tables → tables.read_tables"] --> grid["grid.find_tables"]
  s3 --> settle["_settle → doubtful.settle"]
  s3 --> decorate["_decorate → decorate.decorate_page"] --> ornaments["ornaments.find_decoration"] & rules["rules.printed_rules"]
  s3 --> letter["_letter → initials.letter_caps"]
  s3 --> again["_second_reading → second.read_again → _read_page"]
  s3 --> claim["_claim → leftovers.claim_leftovers"] --> pieces["shared.model.ink_claims.page_pieces"]
  again -.->|"second_reader (fête, when installed)"| fete["FeteReader.read_lines"] --> fpool[["fête worker (GPU)"]]:::ext
  again --> merge2["second.second_reading"]
  again --> alone["alone.lines_to_ask / read_alone"]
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
  s4 --> loop["stages.font_loop.loop_control.run_font_loop"]
  s4 --> inplace["_reread_in_place"] --> reread
  s4 -.->|"font_loop"| gparts["glyphs.glyph_parts"]
  loop -.->|"labeler"| assign["SlantStyles.assign"]
  loop -.->|"glyphs"| refine["ShapeClusterer.refine"]
  loop -.->|"fonts"| build["TracedFonts.build"] --> buildfont["fonts.build_font"]
  loop -.->|"comparer"| cmpfit["ClusterFit.compare"]
  loop -.->|"corrector"| correct["NeighbourCorrector.correct"]
  loop -.->|"words"| wcheck["FontWordCheck.check"]
  s4 -.->|"initials"| initials["initials.build_initials → _build"]
  refine --> cuts["_initial_cuts / _recut / _measure / _prototypes"]
  correct --> nbrs["_asked / _neighbours / _worth_changing"] --> lexicon
  buildfont --> trace["outlines._trace"] & wfont["fontfile._write_font (fontTools)"]
  initials --> trace & wfont
  trace --> potrace[["potrace"]]:::ext

  %% ---------- stage 5 ----------
  s5 -.->|"structure"| furn["FurnitureRules.analyze"]
  furn --> booktop["book_top"] & caps["_capital_headers"]
  furn --> markf["mark_furniture"]
  furn --> order["columns.join_columns / order.order_columns / cut_apart / join_split_lines"]
  furn --> notes["sidenotes.place_side_notes"]
  markf --> flines["_furniture_lines"] & mnums["_margin_numbers"] & splitln["_split_line_numbers"]

  %% ---------- stage 6 ----------
  s6 --> inks["inks.find_inks"]
  s6 --> cropregion["_crop_region"]
  cropregion -.->|"cropper"| cropper["OpenCvCropper.crop / clear / color_layer"] --> colorpage["color.color_page"]

  %% ---------- stage 7 ----------
  s7 --> latex["latex_page.book_to_latex"] --> lpage["_page"]
  lpage --> lline["_line → _set_line"] --> wordtex["_placed_word_tex"] --> runs["stages.emit.style_runs.style_runs"]
  lpage --> ltable["_table → tabular.table_tex"]
  lpage --> linit["_initial"] & lrule["_rule"] & limage["_image"]
  s7 --> alto["alto.page_to_alto"] --> aregion["_region → _line"] --> runs
  s7 --> csv["data.write_tables"]
  s7 --> ink["inkcheck.check_ink → _check_page"] --> pieces
  s7 --> report["report.build_report"]

  %% ---------- the decorator around every stage ----------
  deco["shared.core.stage_runner.stage (decorator)"]
  deco --> fp["fingerprint.stage_code"]
  deco --> guard["netguard.no_network"]
  deco --> dump["serialize.dump_book"]
```

## Reading notes

- **Order.** `run_pipeline` calls the eight stages one after another, each on the previous stage's
  `BookRef`. `shared.core.stage_runner.stage` skips a stage whose cached output has the same key: profile, the stage's
  code closure (`fingerprint.stage_code`), its tools with their setup and models (`identity`), and the
  settings it reads.
- **Page workers.** Stages 1, 2 and 3 call their per-page work through `shared.core.page_workers.map_pages`, which
  runs `--workers` pages at once.
- **Shared hOCR.** Tesseract output is cached beside each image. The probe (stage 2), layout analysis
  (stage 2) and recognition (stage 3) all reach `TesseractConfig.hocr`, so a page is read once per model
  and psm.
- **Kraken engine.** With `stages.first_read.engine=kraken`, the layout slot holds `KrakenLayout` (its `probe`
  still calls `probe.probe_book`) and the recognizers are `KrakenRecognizer`. Otherwise the shape of
  the chart is the same.
- **Settings that change the chart.** With `font_loop.fonts=0`, stage 4 has one style (`OneStyle`), placeholder fonts and
  no word check; with the glyph corrector off too (`font_loop.glyphs=0`), it flags "font loop skipped" and returns.
  `first_read.tables=0`, `first_read.decoration=0` and `first_read.leftovers=0` leave out those steps of stage 3.
- **Second reader.** `second_reader=kraken` puts `kraken.SecondReader` into the recognizers instead of fête, and
  `second_reader=none` leaves both out.
- **Empty slots.** The script tagger and judge slots are empty.
