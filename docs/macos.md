# Running on macOS (Homebrew)

The pipeline is developed on Ubuntu. On a Mac, ingest to emit and the benchmark run with Homebrew's
tools; Kraken, training and LuaLaTeX were not tried.

```
brew install tesseract tesseract-lang djvulibre potrace pkgconf poppler
uv sync        # builds tesserocr against Homebrew's libtesseract
```

Homebrew keeps Tesseract's script models (`Latin`, `Fraktur`, ...) in `share/tessdata/script/`, while
the code asks for them by bare name, as Ubuntu's packages install them. Make one flat folder of links
in `models/tessdata_flat`; `shared/core/repository_paths.py` (`SYSTEM_TESSDATA_FOLDER`) uses it when Ubuntu's folder is
not there:

```
mkdir -p models/tessdata_flat
ln -sf "$(brew --prefix)"/share/tessdata/*.traineddata "$(brew --prefix)"/share/tessdata/script/*.traineddata models/tessdata_flat/
ln -sfn "$(brew --prefix)"/share/tessdata/configs models/tessdata_flat/configs
```

Then add our fine-tuned models as on Ubuntu; `fetch-models` finds the same folder:

```
uv run cassiodorus fetch-models
```

Stage 6 measures letters in the rebuilt fonts with Pillow, which needs FriBidi for it. Homebrew installs FriBidi
with Tesseract, but Pillow does not look in Homebrew's folder, and every book then stops in stage 6 with "not
supported without libraqm". Tell it where to look, in each shell or in your shell's profile (`/opt/homebrew` is
Homebrew's folder on Apple chips):

```
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib
uv run python -c "from PIL import features; print(features.check('raqm'))"    # should print True
```

Differences from the development machine: Homebrew installs a newer Tesseract (5.5.6 in December 2026;
these notes were tested with 5.5.5; Ubuntu 24.04 has 5.3.4), so scores are close to, not equal to, the
ones in the README. The memory guard reads `/proc/meminfo`, so
it does nothing on macOS: watch memory yourself on very large books.
