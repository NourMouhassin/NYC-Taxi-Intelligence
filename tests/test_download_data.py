"""Offline tests for the Sprint 1 acquisition and validation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

import download_data as acquisition


class FakeResponse:
    """Minimal requests response used to test streaming downloads."""

    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code
        self.headers = {"Content-Length": str(len(content))}
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            from requests import HTTPError

            raise HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int):
        for start in range(0, len(self.content), max(1, chunk_size)):
            yield self.content[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    """Requests-compatible fake session with a prescribed response sequence."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_trip_url_generation() -> None:
    """The URL generator must use two-digit months and official CloudFront."""
    assert acquisition.trip_url(2024, 1).endswith("yellow_tripdata_2024-01.parquet")
    assert acquisition.trip_url(2024, 12).endswith("yellow_tripdata_2024-12.parquet")
    with pytest.raises(ValueError):
        acquisition.trip_url(2024, 13)


def test_download_retries_and_atomic_rename(tmp_path: Path) -> None:
    """Transient failures retry and only a validated final file is published."""
    destination = tmp_path / "artifact.bin"
    session = FakeSession([RuntimeError("connection reset"), FakeResponse(b"valid")])
    result = acquisition.download_file(
        "https://example.test/artifact.bin",
        destination,
        session=session,
        retries=2,
        sleep_fn=lambda _: None,
    )
    assert result["status"] == "downloaded"
    assert destination.read_bytes() == b"valid"
    assert not list(tmp_path.glob("*.part"))
    assert len(session.calls) == 2
    assert session.calls[0][1]["timeout"] == acquisition.REQUEST_TIMEOUT


def test_download_http_error_leaves_no_final_file(tmp_path: Path) -> None:
    """Repeated HTTP errors must raise clearly and leave no partial final file."""
    destination = tmp_path / "failed.bin"
    session = FakeSession([FakeResponse(b"no", 503), FakeResponse(b"no", 503)])
    with pytest.raises(RuntimeError, match="Failed to download"):
        acquisition.download_file(
            "https://example.test/failed.bin",
            destination,
            session=session,
            retries=2,
            sleep_fn=lambda _: None,
        )
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))


def test_existing_artifact_is_validated_before_skip(tmp_path: Path) -> None:
    """Existing files are skipped only after their validator succeeds."""
    destination = tmp_path / "existing.txt"
    destination.write_text("verified", encoding="utf-8")
    validator_calls = []
    result = acquisition.download_file(
        "https://example.test/existing.txt",
        destination,
        validator=lambda path: validator_calls.append(path),
    )
    assert result["status"] == "skipped_existing_verified"
    assert validator_calls == [destination]


def _write_tiny_trip_file(path: Path, rows: int = 3) -> None:
    """Create a tiny Parquet fixture with all essential Yellow fields."""
    frame = pd.DataFrame(
        {
            "VendorID": [1] * rows,
            "tpep_pickup_datetime": pd.date_range("2024-01-01", periods=rows, freq="h"),
            "tpep_dropoff_datetime": pd.date_range("2024-01-01 00:10", periods=rows, freq="h"),
            "passenger_count": [1] * rows,
            "trip_distance": [1.0] * rows,
            "PULocationID": [1] * rows,
            "DOLocationID": [2] * rows,
            "fare_amount": [10.0] * rows,
            "total_amount": [12.0] * rows,
        }
    )
    frame.to_parquet(path, index=False)


def test_required_schema_validation_and_manifest_generation(tmp_path: Path, monkeypatch) -> None:
    """The pipeline validates essential columns and writes a truthful manifest."""
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    results_dir = tmp_path / "results"
    docs_dir = tmp_path / "docs"
    for directory in (raw_dir, processed_dir, results_dir, docs_dir):
        directory.mkdir(parents=True)
    parquet_path = raw_dir / "yellow_tripdata_2024-01.parquet"
    _write_tiny_trip_file(parquet_path)
    lookup_path = raw_dir / "taxi_zone_lookup.csv"
    pd.DataFrame(
        [[1, "EWR", "One", "Boro Zone"], [2, "Queens", "Two", "Boro Zone"]],
        columns=acquisition.LOOKUP_COLUMNS,
    ).to_csv(lookup_path, index=False)
    pdf_path = docs_dir / "data_dictionary_trip_records_yellow.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\nfixture")

    monkeypatch.setattr(acquisition, "RAW_DIR", raw_dir)
    monkeypatch.setattr(acquisition, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(acquisition, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(acquisition, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(
        acquisition,
        "validate_geometry",
        lambda path, lookup_ids: {
            "filename": "fixture.parquet",
            "path": str(path),
            "source_url": acquisition.GEOMETRY_URL,
            "size_bytes": 1,
            "sha256": "fixture",
            "row_count": 2,
            "validation_status": "PASS",
        },
    )

    summary = acquisition.run_acquisition_validation(months=[1], download=False)
    manifest = json.loads((results_dir / "data_manifest.json").read_text(encoding="utf-8"))
    inventory = pd.read_csv(results_dir / "data_inventory.csv")
    assert summary["total_trip_rows"] == 3
    assert manifest["total_trip_rows"] == 3
    assert manifest["months_validated"] == [1]
    assert inventory.loc[0, "row_count"] == 3
    assert manifest["monthly_trip_records"][0]["required_columns_present"] is True


def test_safe_zip_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    """Geometry extraction must reject archive members escaping the target."""
    import zipfile

    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../../outside.txt", "bad")
    with pytest.raises(acquisition.DataValidationError, match="Unsafe ZIP"):
        acquisition.safe_extract_zip(archive_path, tmp_path / "extract")
