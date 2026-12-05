import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app  # noqa: E402
from backend.utils import clean_text, preprocess_text  # noqa: E402

client = TestClient(app)


def test_clean_text_removes_urls_digits_and_punctuation():
    raw = "Amazing product!! Check https://example.com/demo?v=2 or www.test.org 123 #AI"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "www" not in cleaned
    assert "example" not in cleaned
    assert "123" not in cleaned
    assert cleaned == "amazing product check or ai"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(42) == ""


def test_preprocess_text_lemmatizes_and_drops_stopwords():
    tokens = preprocess_text("The applications are running very nicely!").split()
    assert "the" not in tokens
    assert "are" not in tokens
    assert "application" in tokens


def test_health_check_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Sentiment Analysis API Running"}


def test_predict_positive_sentiment():
    response = client.post(
        "/predict",
        json={"text": "I absolutely love this application. It works perfectly!"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "Positive"
    assert body["confidence"] and body["confidence"].endswith("%")
    score = float(body["confidence"].rstrip("%"))
    assert 0.0 <= score <= 100.0


def test_predict_negative_sentiment():
    response = client.post(
        "/predict",
        json={"text": "This is the worst experience ever. Completely broken and useless."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "Negative"
    assert body["confidence"] and body["confidence"].endswith("%")


def test_predict_neutral_sentiment():
    response = client.post("/predict", json={"text": "Today is Monday."})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"Positive", "Neutral", "Negative"}
    assert body["text"] == "Today is Monday."


def test_predict_rejects_blank_text():
    response = client.post("/predict", json={"text": "    "})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_predict_requires_text_field():
    response = client.post("/predict", json={})
    assert response.status_code == 422
