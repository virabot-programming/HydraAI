import io
import json
from urllib.parse import urlparse

from advanced_ai.ui import corpus
from advanced_ai.ui.corpus import WikipediaCorpusBuilder


def test_wikipedia_corpus_is_split_and_attributed(tmp_path, monkeypatch) -> None:
    def fake_urlopen(request, timeout):
        assert timeout == 30
        language = urlparse(request.full_url).netloc.split(".")[0]
        pages = [
            {"title": f"{language} page {index}", "extract": (f"{language} article " * 100)}
            for index in range(10)
        ]
        return io.BytesIO(
            json.dumps({"query": {"pages": pages}}).encode("utf-8")
        )

    monkeypatch.setattr(corpus, "urlopen", fake_urlopen)
    monkeypatch.setattr(corpus.time, "sleep", lambda _seconds: None)
    builder = WikipediaCorpusBuilder(tmp_path, pages_per_language=10)

    train_path, valid_path = builder.ensure_corpus()

    train_text = train_path.read_text(encoding="utf-8")
    valid_text = valid_path.read_text(encoding="utf-8")
    attribution = (tmp_path / "data/ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert "tr article" in train_text and "en article" in train_text
    assert "tr article" in valid_text and "en article" in valid_text
    assert "CC BY-SA 4.0" in attribution
    assert "tr.wikipedia.org/wiki/" in attribution
    assert "en.wikipedia.org/wiki/" in attribution
