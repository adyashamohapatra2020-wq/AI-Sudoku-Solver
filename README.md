# Sudoku from a photo

Upload a photo of a printed Sudoku and get it solved. A small web app (FastAPI + a single HTML page) finds the grid with OpenCV, reads the digits with a CNN, and solves the puzzle.

Works best with clear, reasonably lit photos where the whole grid is visible. It isn't tuned for heavily blurred images. If a digit is misread, you can correct it in the grid and press **Solve** again.

## Run it

Needs Python 3.10 or newer (tested on 3.11 and 3.12).

```bash
git clone https://github.com/adityashravan/Soduku-Project
cd Soduku-Project
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000. No photo handy? Click **Puzzle book** or **Newspaper** to try a built-in sample.

The trained model (`sudoku/weights/digit_cnn.npz`, ~400 KB) is in the repo, and the app runs it with plain NumPy. You don't need TensorFlow, PyTorch, or a training run to use it.

### With Docker

```bash
docker build -t sudoku .
docker run -p 8000:8000 sudoku
```

## Using the app

- **Upload:** click the upload box, or drag a photo anywhere onto the page. JPEG, PNG and WebP up to 8 MB.
- **Try a sample:** one-click sample photos, or **Type it in** to enter a puzzle by hand.
- **Watch it work:** a scan line sweeps the photo while a checklist shows the grid being found, the digits being read and the puzzle being solved. Solved digits pop in, and a solved puzzle ends with confetti.
- **Fix mistakes:** digits the model was unsure about are yellow, clashing digits are red. Click a cell, type the right digit, and press **Solve** or Enter. Arrow keys move between cells. The selected cell's row, column and box are highlighted.

Animations are turned off for users whose system is set to reduce motion.

## How it works

1. **Find the grid** (`sudoku/vision.py`). The app picks out large four-sided outlines in the photo. It keeps the one whose inside has 10 evenly spaced horizontal and vertical lines, then straightens it out (perspective correction).
2. **Cut out digits.** The app removes the background and grid lines and splits the board into 81 cells. Each non-empty cell becomes a centred 28×28 crop.
3. **Read digits** (`sudoku/classifier.py`). A small CNN sorts each crop into 1–9 or "not a digit".
4. **Solve** (`sudoku/solver.py`). Backtracking always fills the cell with the fewest options first, so even hard puzzles take milliseconds. The app reports whether the puzzle has one solution, several, or none, and which given digits clash.

The original project report, with the first version of this pipeline, is in [Soduku_documentation.pdf](Soduku_documentation.pdf).

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/solve-image` | multipart, field `file` | `grid` (digits read), `solution`, `status`, `message`, `confidence`, `low_confidence`, `conflicts`, `givens` |
| `POST` | `/api/solve-grid` | `{"grid": [[...9 ints...] x9]}`, 0 = empty | `solution`, `status`, `message`, `conflicts` |
| `GET` | `/health` | | `{"status": "ok"}` |

`status` is one of `solved`, `multiple`, `unsolvable`, `conflict`, `invalid`, or `too_hard`. Errors: 400 (not an image), 413 (over 8 MB, which you can change with `SUDOKU_MAX_UPLOAD_MB`), 422 (no grid found).

Interactive docs are at http://127.0.0.1:8000/docs.

```bash
curl -F "file=@app/static/samples/newspaper.jpg" http://127.0.0.1:8000/api/solve-image
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the solver, the full photo-to-solution pipeline on the two sample photos, and the API, including bad uploads.

## Retraining the digit model (optional)

The model trains on synthetic Sudoku photos, so no dataset is needed. The training script draws boards in your system fonts, adds rotation, perspective, lighting and noise, and runs them through the same extraction code the app uses.

```bash
pip install -r requirements-train.txt
python -m training.train                      # ~20 min on a laptop CPU, overwrites sudoku/weights/digit_cnn.npz
python -m training.evaluate path/to/photos    # optional: share of real photos solved
```

## Layout

```
app/                FastAPI app
app/static/         upload page (index.html) and sample photos
sudoku/             vision, classifier (NumPy), solver, pipeline
sudoku/weights/     trained model
training/           synthetic data, training, evaluation (needs PyTorch)
tests/              pytest suite
Soduku_documentation.pdf   original project report
```
