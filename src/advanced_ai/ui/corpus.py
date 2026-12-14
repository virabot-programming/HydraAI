"""Download an attributed, small bilingual corpus from Wikimedia for local training."""

import json
import re
import time
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


_USER_AGENT = (
    "HydraAI-1/1.0 "
    "(https://github.com/virabot-programming/Advanced-Neural-Studio-ANS)"
)
_LICENSE = "CC BY-SA 4.0"


class WikipediaCorpusBuilder:
    def __init__(
        self,
        workspace: str | Path,
        pages_per_language: int = 80,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if pages_per_language < 4:
            raise ValueError("pages_per_language must be at least 4")
        self.workspace = Path(workspace)
        self.pages_per_language = pages_per_language
        self.progress = progress or (lambda _message: None)

    def ensure_corpus(self) -> tuple[Path, Path]:
        data_dir = self.workspace / "data"
        train_path = data_dir / "train.txt"
        valid_path = data_dir / "valid.txt"
        attribution_path = data_dir / "ATTRIBUTION.txt"
        if train_path.is_file() and valid_path.is_file() and attribution_path.is_file():
            return train_path, valid_path

        data_dir.mkdir(parents=True, exist_ok=True)
        pages: list[tuple[str, str, str]] = []
        for language in ("tr", "en"):
            pages.extend(self._fetch_language(language))

        training_pages = []
        validation_pages = []
        for index, page in enumerate(pages):
            (validation_pages if index % 10 == 0 else training_pages).append(page)

        if len(training_pages) < 2 or len(validation_pages) < 2:
            raise RuntimeError("Wikimedia returned too few usable articles to train")

        train_path.write_text(self._format_pages(training_pages), encoding="utf-8")
        valid_path.write_text(self._format_pages(validation_pages), encoding="utf-8")
        attribution_path.write_text(
            self._format_attribution(pages),
            encoding="utf-8",
        )
        return train_path, valid_path

    def _fetch_language(self, language: str) -> list[tuple[str, str, str]]:
        pages: list[tuple[str, str, str]] = []
        seen_titles: set[str] = set()
        attempts = 0
        max_attempts = max(8, self.pages_per_language // 2)
        while len(pages) < self.pages_per_language and attempts < max_attempts:
            attempts += 1
            self.progress(
                f"Fetching {language.upper()} Wikipedia: "
                f"{len(pages)}/{self.pages_per_language} articles"
            )
            query = urlencode(
                {
                    "action": "query",
                    "generator": "random",
                    "grnnamespace": 0,
                    "grnlimit": min(50, self.pages_per_language - len(pages)),
                    "prop": "extracts",
                    "explaintext": 1,
                    "exchars": 8000,
                    "format": "json",
                    "formatversion": 2,
                }
            )
            request = Request(
                f"https://{language}.wikipedia.org/w/api.php?{query}",
                headers={"User-Agent": _USER_AGENT},
            )
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)

            for page in payload.get("query", {}).get("pages", []):
                title = page.get("title", "").strip()
                extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()
                if title in seen_titles or len(extract) < 500:
                    continue
                seen_titles.add(title)
                pages.append((language, title, extract))
                if len(pages) == self.pages_per_language:
                    break
            time.sleep(0.1)

        if len(pages) < 4:
            raise RuntimeError(
                f"Could not download enough usable {language.upper()} Wikipedia articles"
            )
        return pages

    @staticmethod
    def _format_pages(pages: list[tuple[str, str, str]]) -> str:
        return "\n\n".join(f"{title}\n{text}" for _, title, text in pages) + "\n"

    @staticmethod
    def _format_attribution(pages: list[tuple[str, str, str]]) -> str:
        lines = [
            "Hydra AI 1 training corpus",
            "Source: random article extracts from the Turkish and English Wikipedias.",
            f"License: {_LICENSE} (https://creativecommons.org/licenses/by-sa/4.0/)",
            "Extracts are plaintext, limited to 8000 characters, and whitespace-normalized.",
            "Please retain this file and the article links when redistributing the corpus.",
            "",
        ]
        lines.extend(
            f"- {title} ({language.upper()}): "
            f"https://{language}.wikipedia.org/wiki/"
            f"{quote(title.replace(' ', '_'), safe='')}"
            for language, title, _ in pages
        )
        return "\n".join(lines) + "\n"
