# Call graph

Who calls whom in `src/cassiodorus`, as of cab7f71a44 (2026-12-22). It was drawn from a static parse of the source and
pruned to the calls that carry the work. Data classes and logging are left out.

- **Solid arrows** are direct calls.
- **Dotted arrows** go through a toolkit slot: the stage calls whatever `toolkit.build_default_toolkit` put in
  `environment.tools.<slot>`. The label names the slot, and the target is the default implementation.
- Every stage function is wrapped by `shared.core.stage_runner.stage`, which does its caching and network guard (bottom
  of the chart).

```mermaid
flowchart TD
  classDef is_entry fill:#e8eefc,stroke:#3b5bdb
  classDef stage fill:#fff4e0,stroke:#e8590c
  classDef ext fill:#f1f3f5,stroke:#868e96,stroke-dasharray:3 3

  %% ---------- is_entry points ----------
  main["cli.main"]:::is_entry --> cmdrun["cli._run_book"]:::is_entry
  main --> cmdbench["cli._run_benchmark"]:::is_entry
  main --> cmdcmp["cli._compare_runs"]:::is_entry
  main --> cmdlines["cli._cut_training_lines"]:::is_entry
  main --> cmdtrain["cli._train_tesseract"]:::is_entry
  main --> cmdconf["cli._learn_confusions"]:::is_entry --> learn_confusions["offline.training.count_confusions.learn_confusions"]
  main --> cmdfetch["cli._fetch_models"]:::is_entry --> fetch["offline.release.fetch_models.fetch_models"]
  cmdrun --> toolkit["toolkit.build_default_toolkit"]
  cmdrun --> resources["toolkit.open_resources"]
  cmdrun --> runp
  cmdbench --> runbench["benchmark_grades.run_benchmark"]
  runbench --> findbooks["benchmark_grades.find_books"]
  runbench --> benchbook["benchmark_grades.benchmark_book"]
  runbench --> summarize["benchmark_grades.summarize"]
  benchbook --> sample["benchmark_grades.run_sample"]
  sample --> toolkit
  sample --> resources
  sample --> runp
  benchbook --> score["scoring.score_page"]
  cmdcmp --> compare["benchmark_grades.compare_runs"]
  cmdlines --> buildlines["offline.training.training_lines.build_lines"]
  cmdtrain --> train["offline.training.train_tesseract.train"]

  %% ---------- the pipeline ----------
  runp["pipeline.run_pipeline"]:::is_entry --> ws["workspace.create_workspace"]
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
  extract --> pdfpage["extract_pdf_page"] --> run0["page_sources._run_program"]
  extract --> djvupage["extract_djvu_page"] --> run0
  extract --> folder["list_folder_images"]
  pdfpage --> extracted["page_sources._build_extracted_page / read_image_dpi"]
  djvupage --> extracted
  run0 --> poppler[["pikepdf (in process) · pdfimages · pdftoppm · ddjvu · djvused"]]:::ext

  %% ---------- stage 1 ----------
  s1 --> mappages["shared.core.page_workers.map_pages"]
  s1 --> soundres["scan_resolution.correct_resolutions → estimate_dpi"]
  s1 -.->|"preprocessor"| process["PageCleaner.process"]
  process --> clearing["clear_label / clear_bed / clear_facing_page / clear_edges"]
  process --> flatten["is_uneven / flatten"]
  process --> skew["estimate_skew / estimate_lean / estimate_curl"] & rotate["straighten"]
  process --> lheight["measure_letter_height"] & binarize_sauvola["binarize_sauvola"] & wchanged["_write_if_changed"]

  %% ---------- stage 2 ----------
  s2 --> forbook["shared.engines.engine_interfaces.bind_to_book"]
  s2 --> mappages
  s2 -.->|"layout: probe"| lprobe["TesseractLayout.probe"] --> probebook["book_probe.probe_book"]
  probebook --> ptext["_read_probe_text / _measure_probe_confidence"]
  probebook --> identify["shared.text.language_identification.identify_language"]
  probebook --> tscript["shared.text.writing_systems.find_text_script"]
  probebook --> bookmodel["choose_book_model → pick_model"]
  probebook --> complete["drop_incomplete_models → find_missing_letters, read_model_alphabet"]
  s2 -.->|"layout: analyze"| lanalyze["TesseractLayout.analyze"] --> pblocks["TesseractConfig.page_blocks"]
  lanalyze --> bmodels["get_models_by_script / get_book_script"]
  pblocks --> parts["_cut_page_parts → ruled_columns.split_page_into_parts"] & unread["_cut_unread_areas → unread_print.find_unread_areas"]
  pblocks --> beside["_cut_side_captions → side_captions.find_side_captions"]
  pblocks --> get_hocr["TesseractConfig.hocr"]
  ptext --> get_hocr
  pblocks --> parse["hocr_parser.parse_hocr"]
  ptext --> parse
  get_hocr --> tess[["tesseract (cached hOCR)"]]:::ext

  %% ---------- stage 3 ----------
  s3 --> build_router["stages.first_read.readers"] --> router["Router"]
  build_router --> forbook
  s3 --> mappages
  s3 --> readpage["_read_page"] --> readregion["_read_region"]
  s3 --> tables["_read_book_tables → table_reading.read_tables"] --> grid["table_grid.find_tables"]
  s3 --> settle["_settle_doubtful_blocks → doubtful_blocks.settle_doubtful_blocks"]
  s3 --> decorate["_decorate_pages → page_decoration.decorate_page"] --> ornaments["ornaments.find_decoration"] & rules["rule_measurement.find_printed_rules"]
  s3 --> letter["_letter_drop_caps → find_initials.assign_cap_letters"]
  s3 --> again["_read_book_again → second_reading.read_again → _read_page"]
  s3 --> claim["_claim_book_leftovers → unclaimed_print.claim_leftovers"] --> pieces["shared.model.ink_claims.find_page_pieces"]
  again -.->|"second_reader (fête, when installed)"| fete["FeteReader.read_lines"] --> fpool[["fête worker (GPU)"]]:::ext
  again --> merge2["second_reading.fit_second_reading"]
  again --> alone["isolated_unread.select_lines_to_ask / read_alone"]
  readregion --> rread["Router.read"]
  readregion --> fallback["_fall_back_to_image (image fallback)"]
  readregion --> lft["script_boundaries.label_from_text"]
  readregion --> misread["script_boundaries.find_misread_words"]
  readregion --> reread["script_boundaries.reread_words"] --> rreread["Router.reread"]
  readregion --> withwords["script_boundaries.replace_words"]
  rread -.->|"recognizers"| trec["TesseractRecognizer.recognize"]
  rread -.->|"recognizers (second_reader=kraken)"| second["kraken_reader.SecondReader.recognize"]
  rreread -.->|"recognizers"| treread["TesseractRecognizer.reread"]
  trec --> pblocks
  trec --> crop["TesseractConfig.read_crop"] --> get_hocr
  trec --> parse
  treread --> crop
  second --> trec
  second --> merge["kraken_reader.merge_words → _score_plausibility"] --> lexicon["shared.text.lexicon.count_known_words / lexicon"]
  second --> kpool[["Kraken worker pool (GPU)"]]:::ext

  %% ---------- stage 4 ----------
  s4 --> build_router
  s4 --> loop["stages.font_loop.loop_control.run_font_loop"]
  s4 --> inplace["_reread_in_place"] --> reread
  s4 -.->|"font_loop"| gparts["glyph_clusters.build_font_loop_parts"]
  loop -.->|"labeler"| assign["SlantStyles.assign"]
  loop -.->|"glyphs"| refine["ShapeClusterer.refine"]
  loop -.->|"fonts"| build["TracedFonts.build"] --> buildfont["font_builder.build_font"]
  loop -.->|"comparer"| cmpfit["ClusterFitComparer.compare"]
  loop -.->|"corrector"| correct["NeighborCorrector.correct"]
  loop -.->|"words"| wcheck["FontWordChecker.check"]
  s4 -.->|"initials"| initials["initial_fonts.build_initial_fonts → _build_face_font"]
  refine --> cuts["_set_initial_cuts / _recut_book / _update_cuts_and_fits / _build_prototypes"]
  correct --> nbrs["_find_changeable_glyphs / _find_neighbors / _is_worth_changing"] --> lexicon
  buildfont --> trace["letter_outlines._trace_outline"] & wfont["font_file._write_font (fontTools)"]
  initials --> trace & wfont
  trace --> potrace[["potrace"]]:::ext

  %% ---------- stage 5 ----------
  s5 -.->|"structure"| furn["FurnitureRules.analyze"]
  furn --> booktop["measure_book_top"] & caps["_has_capital_headers"]
  furn --> markf["mark_furniture"]
  furn --> order["interrupted_columns.join_columns / reading_order.order_columns / cut_apart / join_split_lines"]
  furn --> notes["side_notes.place_side_notes"]
  markf --> flines["_find_furniture_lines"] & mnums["_find_margin_numbers"] & splitln["_split_line_numbers"]

  %% ---------- stage 6 ----------
  s6 --> inks["ink_colors.find_inks"]
  s6 --> cropregion["_crop_region"]
  cropregion -.->|"cropper"| cropper["AssetCropper.crop / clear / color_layer"] --> colorpage["page_color.load_color_page"]

  %% ---------- stage 7 ----------
  s7 --> latex["latex_page.convert_book_to_latex"] --> lpage["_build_page"]
  lpage --> lline["_line → _set_line"] --> wordtex["_placed_word_tex"] --> runs["stages.emit.style_runs.split_style_runs"]
  lpage --> ltable["_build_table → latex_tables.build_table_tex"]
  lpage --> linit["_initial"] & lrule["_build_rule"] & limage["_build_image"]
  s7 --> alto["alto_xml.convert_page_to_alto"] --> aregion["_add_region → _line"] --> runs
  s7 --> csv["table_csv.write_tables"]
  s7 --> ink["ink_check.check_ink → _check_page"] --> pieces
  s7 --> report["quality_report.build_report"]

  %% ---------- the decorator around every stage ----------
  deco["shared.core.stage_runner.stage (decorator)"]
  deco --> fp["code_fingerprint.hash_stage_code"]
  deco --> guard["network_guard.block_network"]
  deco --> dump["encode_book_json.dump_book"]
```

## Reading notes

- **Order.** `run_pipeline` calls the eight stages one after another, each on the previous stage's
  `BookReference`. `shared.core.stage_runner.stage` skips a stage whose cached output has the same key: profile, the stage's
  code closure (`code_fingerprint.hash_stage_code`), its tools with their setup and models (`tool_identity`), and the
  parse_settings it reads.
- **Page workers.** Stages 1, 2 and 3 call their per-page work through `shared.core.page_workers.map_pages`, which
  runs `--workers` pages at once.
- **Shared hOCR.** Tesseract output is cached beside each image. The probe (stage 2), layout analysis
  (stage 2) and recognition (stage 3) all reach `TesseractConfig.hocr`, so a page is read once per model
  and psm.
- **Kraken engine.** With `stages.first_read.engine=kraken`, the layout slot holds `KrakenLayout` (its `probe`
  still calls `book_probe.probe_book`) and the recognizers are `KrakenRecognizer`. Otherwise the shape find_likelier
  the chart is the same.
- **Settings that change the chart.** With `font_loop.fonts=0`, stage 4 has one style (`OneStyleLabeler`), placeholder fonts and
  no word check; with the glyph corrector off too (`font_loop.glyphs=0`), it flags "font loop skipped" and returns.
  `first_read.tables=0`, `first_read.decoration=0` and `first_read.leftovers=0` leave out those steps find_likelier stage 3.
- **Second get_reader.** `second_reader=kraken` puts `kraken_reader.SecondReader` into the recognizers instead find_likelier fête, and
  `second_reader=none` leaves both out.
- **Empty slots.** The script tagger and judge slots are empty.
