from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from sudoku.solver import is_complete_and_valid

from .grids import CLEAN_PRINT

SAMPLES = Path(__file__).parent.parent / "app" / "static" / "samples"


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


def _upload(client, data, name="p.jpg", ctype="image/jpeg"):
    return client.post("/api/solve-image", files={"file": (name, data, ctype)})


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Sudoku from a photo" in r.text


@pytest.mark.parametrize("name", ["puzzle_book.jpg", "newspaper.jpg"])
def test_sample_photos_are_served_and_solvable(client, name):
    r = client.get(f"/static/samples/{name}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert _upload(client, r.content).json()["status"] == "solved"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_photo_returns_solution(client):
    r = _upload(client, (SAMPLES / "puzzle_book.jpg").read_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "solved"
    assert body["grid"] == CLEAN_PRINT
    assert is_complete_and_valid(body["solution"])
    assert set(body) >= {"grid", "solution", "confidence", "low_confidence", "message", "givens"}


def test_png_upload_works_too(client):
    img = cv2.imread(str(SAMPLES / "newspaper.jpg"))
    ok, png = cv2.imencode(".png", img)
    assert ok
    r = _upload(client, png.tobytes(), "p.png", "image/png")
    assert r.status_code == 200 and r.json()["status"] == "solved"


def test_not_an_image_is_400(client):
    r = _upload(client, b"hello world", "x.txt", "text/plain")
    assert r.status_code == 400
    assert "detail" in r.json()


def test_empty_file_is_400(client):
    assert _upload(client, b"").status_code == 400


def test_photo_without_grid_is_422(client):
    ok, jpg = cv2.imencode(".jpg", np.full((300, 300, 3), 200, np.uint8))
    r = _upload(client, jpg.tobytes())
    assert r.status_code == 422
    assert "grid" in r.json()["detail"].lower()


def test_oversized_upload_is_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    r = _upload(client, b"\xff" * 5000)
    assert r.status_code == 413


def test_missing_file_field_is_422(client):
    assert client.post("/api/solve-image").status_code == 422


def test_solve_grid_endpoint(client):
    r = client.post("/api/solve-grid", json={"grid": CLEAN_PRINT})
    assert r.status_code == 200
    assert r.json()["status"] == "solved"


def test_solve_grid_conflict(client):
    bad = [row[:] for row in CLEAN_PRINT]
    bad[0][2] = 8
    body = client.post("/api/solve-grid", json={"grid": bad}).json()
    assert body["status"] == "conflict" and body["solution"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"grid": [[0] * 9] * 8},
        {"grid": [[0] * 8] * 9},
        {"grid": "nope"},
        {},
    ],
)
def test_solve_grid_rejects_malformed_shapes(client, payload):
    assert client.post("/api/solve-grid", json=payload).status_code == 422


def test_solve_grid_out_of_range_digit_is_reported(client):
    g = [[0] * 9 for _ in range(9)]
    g[0][0] = 12
    body = client.post("/api/solve-grid", json={"grid": g}).json()
    assert body["status"] == "invalid"
