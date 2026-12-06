"""Download and validate the official NYC TLC Yellow Taxi 2024 data.

This module intentionally stops at Sprint 1 acquisition and validation.  It
does not implement exploratory analysis, machine learning, forecasting,
spatial clustering, or a dashboard.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd
import requests
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

TLC_SOURCE_PAGE = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
TRIP_URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_{year}-{month:02d}.parquet"
)
LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
# The current TLC page labels this link "Taxi Zone Shapefile (PARQUET)" but
# its official href remains the historical ZIP endpoint.  Keep the exact href
# and validate the content after download instead of silently substituting data.
GEOMETRY_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
DATA_DICTIONARY_URL = (
    "https://www.nyc.gov/assets/tlc/downloads/pdf/"
    "data_dictionary_trip_records_yellow.pdf"
)

REQUEST_TIMEOUT: tuple[float, float] = (15.0, 120.0)
MAX_RETRIES = 4
CHUNK_SIZE = 1024 * 1024
YELLOW_REQUIRED_COLUMNS = {
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
    "total_amount",
}
LOOKUP_COLUMNS = ["LocationID", "Borough", "Zone", "service_zone"]
DIRECT_DEPENDENCIES = [
    "pandas",
    "numpy",
    "pyarrow",
    "duckdb",
    "matplotlib",
    "seaborn",
    "scikit-learn",
    "xgboost",
    "statsmodels",
    "geopandas",
    "shapely",
    "pyproj",
    "plotly",
    "dash",
    "requests",
    "tqdm",
    "pytest",
    "jupyter",
]

LOGGER = logging.getLogger("nyc_taxi_acquisition")


class DataValidationError(ValueError):
    """Raised when a downloaded data artifact fails a required validation."""


def trip_url(year: int, month: int) -> str:
    """Return the official TLC Parquet URL for one Yellow Taxi month.

    Args:
        year: Four-digit data year.
        month: Calendar month from 1 through 12.

    Returns:
        The official CloudFront URL for the requested monthly Parquet file.

    Raises:
        ValueError: If ``month`` is outside the calendar range.
    """
    if month not in range(1, 13):
        raise ValueError(f"month must be between 1 and 12, got {month}")
    return TRIP_URL_TEMPLATE.format(year=year, month=month)


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute the SHA-256 digest of a file using bounded memory.

    Args:
        path: File to hash.
        chunk_size: Number of bytes read per iteration.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sleep(seconds: float) -> None:
    """Sleep for retry backoff; separated for deterministic unit tests."""
    time.sleep(seconds)


def _response_content_length(response: Any) -> int | None:
    """Read an optional HTTP content length from a response."""
    raw_value = response.headers.get("Content-Length")
    if raw_value is None:
        return None
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return None


def download_file(
    url: str,
    destination: Path,
    *,
    timeout: tuple[float, float] = REQUEST_TIMEOUT,
    retries: int = MAX_RETRIES,
    session: requests.Session | Any | None = None,
    validator: Callable[[Path], Any] | None = None,
    sleep_fn: Callable[[float], None] = _sleep,
) -> dict[str, Any]:
    """Stream one URL to disk with retries and an atomic final rename.

    Args:
        url: Source URL.
        destination: Final destination path.
        timeout: ``(connect_timeout, read_timeout)`` in seconds.
        retries: Maximum number of HTTP attempts.
        session: Optional requests-compatible session, useful for tests.
        validator: Optional callable used to verify an existing or downloaded
            artifact before it is accepted.
        sleep_fn: Backoff function; injectable to avoid delays in tests.

    Returns:
        A record containing the URL, destination, status, size, and SHA-256.

    Raises:
        RuntimeError: If all attempts fail or the downloaded artifact fails
            validation.
    """
    if retries < 1:
        raise ValueError("retries must be at least 1")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    client = session or requests.Session()

    if destination.exists():
        try:
            if destination.stat().st_size == 0:
                raise DataValidationError("existing file is empty")
            if validator is not None:
                validator(destination)
            return {
                "url": url,
                "path": str(destination),
                "status": "skipped_existing_verified",
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        except (OSError, DataValidationError, ValueError, ImportError) as error:
            LOGGER.warning("Existing file failed validation and will be replaced: %s (%s)", destination, error)

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".part",
                dir=destination.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                response = client.get(
                    url,
                    stream=True,
                    timeout=timeout,
                    headers={"User-Agent": "NYC-Taxi-Intelligence/1.0"},
                )
                response.raise_for_status()
                expected_bytes = _response_content_length(response)
                progress = tqdm(
                    total=expected_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=destination.name,
                    leave=False,
                )
                try:
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            temporary_file.write(chunk)
                            progress.update(len(chunk))
                finally:
                    progress.close()
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            if temporary_path.stat().st_size == 0:
                raise RuntimeError("HTTP response produced an empty file")
            if validator is not None:
                validator(temporary_path)
            os.replace(temporary_path, destination)
            return {
                "url": url,
                "path": str(destination),
                "status": "downloaded",
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "attempt": attempt,
            }
        except (requests.RequestException, OSError, RuntimeError, DataValidationError, ValueError) as error:
            last_error = error
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if attempt < retries:
                delay = float(2 ** (attempt - 1))
                LOGGER.warning(
                    "Download attempt %d/%d failed for %s: %s; retrying in %.1fs",
                    attempt,
                    retries,
                    url,
                    error,
                    delay,
                )
                sleep_fn(delay)
        finally:
            response = locals().get("response")
            close_method = getattr(response, "close", None)
            if callable(close_method):
                close_method()

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_error}")


def _json_default(value: Any) -> Any:
    """Convert common scientific Python values to JSON-compatible values."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically so an interrupted run cannot corrupt a report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def safe_extract_zip(zip_path: Path, destination: Path) -> list[Path]:
    """Safely extract a ZIP archive without permitting path traversal.

    Args:
        zip_path: ZIP archive from an official source.
        destination: Directory under which members will be extracted.

    Returns:
        Paths to extracted members.

    Raises:
        DataValidationError: If the archive is invalid or contains an unsafe
            member path.
    """
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    try:
        archive = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as error:
        raise DataValidationError(f"Invalid ZIP archive: {zip_path}") from error

    extracted: list[Path] = []
    with archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise DataValidationError(f"Corrupt ZIP member: {bad_member}")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if os.path.commonpath([str(root), str(target)]) != str(root):
                raise DataValidationError(f"Unsafe ZIP member path: {member.filename}")
            archive.extract(member, destination)
            extracted.append(target)
    return extracted


def _parquet_date_range(path: Path, column: str) -> tuple[str | None, str | None]:
    """Find Parquet timestamp bounds by iterating record batches."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    minimum: Any = None
    maximum: Any = None
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(columns=[column], batch_size=100_000):
        values = batch.column(0)
        if values.null_count == len(values):
            continue
        batch_min = pc.min(values).as_py()
        batch_max = pc.max(values).as_py()
        if batch_min is not None and (minimum is None or batch_min < minimum):
            minimum = batch_min
        if batch_max is not None and (maximum is None or batch_max > maximum):
            maximum = batch_max
    return (
        minimum.isoformat() if minimum is not None else None,
        maximum.isoformat() if maximum is not None else None,
    )


def validate_parquet_file(
    path: Path,
    source_url: str,
    *,
    required_columns: Iterable[str] = YELLOW_REQUIRED_COLUMNS,
) -> dict[str, Any]:
    """Validate Parquet metadata and essential Yellow Taxi columns.

    Args:
        path: Local Parquet path.
        source_url: Official source URL recorded in the result.
        required_columns: Columns that must be present.

    Returns:
        A bounded-memory metadata record with row count, schema, and pickup
        date range.

    Raises:
        DataValidationError: If the file cannot be read or required columns
            are missing.
    """
    try:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        schema = parquet_file.schema_arrow
    except Exception as error:  # pyarrow has several backend-specific errors.
        raise DataValidationError(f"Unable to read Parquet metadata: {path}") from error

    column_names = schema.names
    missing_columns = sorted(set(required_columns) - set(column_names))
    if missing_columns:
        raise DataValidationError(f"{path.name} is missing required columns: {missing_columns}")
    minimum, maximum = _parquet_date_range(path, "tpep_pickup_datetime")
    schema_signature = {field.name: str(field.type) for field in schema}
    expected_year_match = re.search(r"yellow_tripdata_(\d{4})-\d{2}\.parquet", source_url)
    expected_year = int(expected_year_match.group(1)) if expected_year_match else None
    observed_years = {
        int(value[:4])
        for value in (minimum, maximum)
        if value is not None and len(value) >= 4 and value[:4].isdigit()
    }
    date_range_warning = None
    if expected_year is not None and any(year != expected_year for year in observed_years):
        date_range_warning = (
            f"Pickup-date bounds include years outside expected {expected_year}: "
            f"{sorted(observed_years)}"
        )
    return {
        "filename": path.name,
        "path": str(path),
        "source_url": source_url,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "row_count": parquet_file.metadata.num_rows,
        "column_count": parquet_file.metadata.num_columns,
        "columns": column_names,
        "data_types": schema_signature,
        "schema_signature": schema_signature,
        "created_by": parquet_file.metadata.created_by,
        "min_pickup_datetime": minimum,
        "max_pickup_datetime": maximum,
        "expected_year": expected_year,
        "observed_years_in_bounds": sorted(observed_years),
        "pickup_date_range_warning": date_range_warning,
        "required_columns_present": True,
        "validation_status": "PASS",
    }


def _schema_difference(
    expected: Mapping[str, str], actual: Mapping[str, str]
) -> dict[str, Any]:
    """Describe column and type differences between two schema signatures."""
    expected_keys = set(expected)
    actual_keys = set(actual)
    return {
        "missing_columns": sorted(expected_keys - actual_keys),
        "additional_columns": sorted(actual_keys - expected_keys),
        "type_changes": {
            name: {"expected": expected[name], "actual": actual[name]}
            for name in sorted(expected_keys & actual_keys)
            if expected[name] != actual[name]
        },
    }


def validate_trip_files(paths: Sequence[Path], urls: Sequence[str]) -> list[dict[str, Any]]:
    """Validate all monthly files and annotate cross-month schema compatibility.

    Args:
        paths: Monthly Parquet files in chronological order.
        urls: Matching official source URLs.

    Returns:
        One validation record per file, including exact total row count data at
        the record level and schema differences where present.

    Raises:
        DataValidationError: If path and URL counts differ or a file is invalid.
    """
    if len(paths) != len(urls):
        raise DataValidationError("Each trip file must have exactly one source URL")
    records = [validate_parquet_file(path, url) for path, url in zip(paths, urls)]
    baseline = records[0]["schema_signature"] if records else {}
    for record in records:
        difference = _schema_difference(baseline, record["schema_signature"])
        record["schema_compatible"] = not any(difference.values())
        record["schema_difference"] = difference
    return records


def validate_lookup_table(path: Path) -> dict[str, Any]:
    """Validate the official taxi-zone lookup CSV and its join key.

    Args:
        path: Local lookup CSV path.

    Returns:
        A validation record with row count, columns, missing-value counts, and
        unique numeric ``LocationID`` values.

    Raises:
        DataValidationError: If schema, uniqueness, or required values fail.
    """
    try:
        frame = pd.read_csv(path, dtype={"LocationID": "Int64"})
    except Exception as error:
        raise DataValidationError(f"Unable to read taxi-zone lookup CSV: {path}") from error
    if frame.columns.tolist() != LOOKUP_COLUMNS:
        raise DataValidationError(
            f"Unexpected lookup columns: {frame.columns.tolist()} (expected {LOOKUP_COLUMNS})"
        )
    if frame["LocationID"].isna().any():
        raise DataValidationError("Taxi-zone lookup contains missing LocationID values")
    if frame["LocationID"].duplicated().any():
        raise DataValidationError("Taxi-zone lookup contains duplicate LocationID values")
    missing_values = {column: int(frame[column].isna().sum()) for column in LOOKUP_COLUMNS}
    spatial_mask = (
        frame["service_zone"].notna()
        & frame["Zone"].notna()
        & frame["service_zone"].str.upper().ne("N/A")
        & frame["Zone"].str.upper().ne("N/A")
    )
    spatial_location_ids = sorted(int(value) for value in frame.loc[spatial_mask, "LocationID"].tolist())
    non_spatial_location_ids = sorted(
        int(value) for value in frame.loc[~spatial_mask, "LocationID"].tolist()
    )
    return {
        "filename": path.name,
        "path": str(path),
        "source_url": LOOKUP_URL,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "row_count": int(len(frame)),
        "columns": LOOKUP_COLUMNS,
        "join_key": "LocationID",
        "unique_join_keys": int(frame["LocationID"].nunique()),
        "min_location_id": int(frame["LocationID"].min()),
        "max_location_id": int(frame["LocationID"].max()),
        "missing_values": missing_values,
        "spatial_location_ids": spatial_location_ids,
        "non_spatial_location_ids": non_spatial_location_ids,
        "validation_status": "PASS",
        "location_ids": sorted(int(value) for value in frame["LocationID"].tolist()),
    }


def _geometry_candidate(path: Path) -> Path:
    """Choose the official extracted shapefile or Parquet geometry artifact."""
    if path.is_file() and path.suffix.lower() == ".parquet":
        return path
    if path.is_file() and path.suffix.lower() == ".zip":
        extract_dir = path.parent / path.stem
        safe_extract_zip(path, extract_dir)
        path = extract_dir
    candidates = sorted(path.rglob("*.shp")) + sorted(path.rglob("*.parquet"))
    if not candidates:
        raise DataValidationError(f"No .shp or .parquet geometry found under {path}")
    return candidates[0]


def validate_geometry(path: Path, lookup_ids: Iterable[int] | None = None) -> dict[str, Any]:
    """Validate official taxi-zone geometries, join keys, CRS, and validity.

    Args:
        path: ZIP, extracted directory, Shapefile, or geometry Parquet path.
        lookup_ids: Optional IDs from the lookup table for join-key comparison.

    Returns:
        A validation record including geometry count, CRS, invalid and missing
        geometry counts, and join-key differences.

    Raises:
        DataValidationError: If the geometry cannot be read or lacks required
            spatial integrity.
    """
    try:
        import geopandas as gpd

        candidate = _geometry_candidate(path)
        frame = gpd.read_parquet(candidate) if candidate.suffix.lower() == ".parquet" else gpd.read_file(candidate)
    except Exception as error:
        if isinstance(error, DataValidationError):
            raise
        raise DataValidationError(f"Unable to read taxi-zone geometries: {path}") from error

    if "LocationID" not in frame.columns:
        raise DataValidationError(f"Geometry file has no LocationID join key: {candidate}")
    if frame["LocationID"].isna().any():
        raise DataValidationError("Geometry file contains missing LocationID values")
    if frame["LocationID"].duplicated().any():
        raise DataValidationError("Geometry file contains duplicate LocationID values")
    if frame.crs is None:
        raise DataValidationError("Geometry file has no coordinate reference system")
    missing_geometry = int(frame.geometry.isna().sum())
    invalid_geometry = int((~frame.geometry.is_valid).sum())
    if missing_geometry or invalid_geometry:
        raise DataValidationError(
            f"Geometry integrity failed: {missing_geometry} missing, {invalid_geometry} invalid"
        )

    geometry_ids = {int(value) for value in frame["LocationID"].tolist()}
    lookup_id_set = set(int(value) for value in lookup_ids) if lookup_ids is not None else None
    missing_from_geometry = sorted(lookup_id_set - geometry_ids) if lookup_id_set is not None else []
    additional_in_geometry = sorted(geometry_ids - lookup_id_set) if lookup_id_set is not None else []
    if missing_from_geometry or additional_in_geometry:
        raise DataValidationError(
            "Geometry/lookup join keys differ: "
            f"missing_from_geometry={missing_from_geometry}, "
            f"additional_in_geometry={additional_in_geometry}"
        )
    return {
        "filename": candidate.name,
        "path": str(candidate),
        "source_url": GEOMETRY_URL,
        "size_bytes": candidate.stat().st_size,
        "sha256": sha256_file(candidate),
        "row_count": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "join_key": "LocationID",
        "unique_join_keys": int(frame["LocationID"].nunique()),
        "crs": frame.crs.to_string(),
        "missing_geometry_count": missing_geometry,
        "invalid_geometry_count": invalid_geometry,
        "missing_from_geometry": missing_from_geometry,
        "additional_in_geometry": additional_in_geometry,
        "validation_status": "PASS",
    }


def _command_output(command: Sequence[str]) -> str | None:
    """Run a read-only command and return stdout, or ``None`` on failure."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _physical_memory_bytes() -> int | None:
    """Read physical memory from macOS tools without requiring sudo."""
    raw = _command_output(["sysctl", "-n", "hw.memsize"])
    if raw and raw.isdigit():
        return int(raw)
    hardware = _command_output(["system_profiler", "SPHardwareDataType"])
    if hardware:
        match = re.search(r"Memory:\s+(\d+)\s+GB", hardware)
        if match:
            return int(match.group(1)) * 1024**3
    return None


def _available_memory_estimate_bytes() -> int | None:
    """Estimate available macOS memory from free, inactive, and speculative pages."""
    output = _command_output(["vm_stat"])
    if not output:
        return None
    page_size_match = re.search(r"page size of (\d+) bytes", output)
    if not page_size_match:
        return None
    page_size = int(page_size_match.group(1))
    total_pages = 0
    for label in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(rf"{re.escape(label)}:\s+(\d+)", output)
        if match:
            total_pages += int(match.group(1))
    return total_pages * page_size


def collect_environment_report(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Collect reproducibility information for macOS, Python, Git, and disk.

    Args:
        project_root: Project path used for disk-space and Git checks.

    Returns:
        A JSON-serializable environment report.
    """
    disk = shutil.disk_usage(project_root)
    python_commands = ["python", "python3", "python3.11", "python3.12"]
    python_versions: dict[str, str | None] = {}
    for command in python_commands:
        executable = shutil.which(command)
        version = _command_output([executable, "--version"]) if executable else None
        python_versions[command] = version
    installed_packages: dict[str, str | None] = {}
    for package in DIRECT_DEPENDENCIES:
        try:
            installed_packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed_packages[package] = None
    git_version = _command_output(["git", "--version"])
    macos_version = _command_output(["sw_vers", "-productVersion"]) or platform.mac_ver()[0]
    hardware_output = _command_output(["system_profiler", "SPHardwareDataType"]) or ""
    chip_match = re.search(r"Chip:\s*(.+)", hardware_output)
    cpu_name = _command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    if cpu_name is None and chip_match:
        cpu_name = chip_match.group(1).strip()
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "operating_system": platform.platform(),
        "macos_version": macos_version,
        "cpu_architecture": platform.machine(),
        "cpu": cpu_name,
        "physical_memory_bytes": _physical_memory_bytes(),
        "physical_memory_gib": (
            _physical_memory_bytes() / 1024**3 if _physical_memory_bytes() is not None else None
        ),
        "available_memory_estimate_bytes": _available_memory_estimate_bytes(),
        "available_memory_estimate_gib": (
            _available_memory_estimate_bytes() / 1024**3
            if _available_memory_estimate_bytes() is not None
            else None
        ),
        "disk_total_bytes": disk.total,
        "disk_used_bytes": disk.used,
        "disk_free_bytes": disk.free,
        "disk_free_gib": disk.free / 1024**3,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_versions_found": python_versions,
        "git_version": git_version,
        "git_available": git_version is not None,
        "installed_direct_dependencies": installed_packages,
    }


def _validate_pdf(path: Path) -> dict[str, Any]:
    """Validate that a downloaded documentation artifact is a nonempty PDF."""
    with path.open("rb") as file_handle:
        header = file_handle.read(5)
    if header != b"%PDF-":
        raise DataValidationError(f"Downloaded documentation is not a PDF: {path}")
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _validate_zip(path: Path) -> dict[str, Any]:
    """Validate that a downloaded geometry artifact is a readable ZIP."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names:
            raise DataValidationError(f"Geometry ZIP is empty: {path}")
        if not any(name.lower().endswith((".shp", ".parquet")) for name in names):
            raise DataValidationError(f"Geometry ZIP has no Shapefile or Parquet member: {path}")
    return {"path": str(path), "member_count": len(names), "sha256": sha256_file(path)}


def _directory_size(path: Path) -> int:
    """Return total file bytes below a directory."""
    return sum(file_path.stat().st_size for file_path in path.rglob("*") if file_path.is_file())


def run_acquisition_validation(
    *,
    year: int = 2024,
    months: Iterable[int] = range(1, 13),
    download: bool = True,
) -> dict[str, Any]:
    """Download selected official artifacts and generate validation reports.

    Args:
        year: Trip-record year.
        months: Months to download and validate; January only is the smoke test.
        download: If false, validate existing artifacts without HTTP requests.

    Returns:
        A summary containing report paths, monthly records, row totals, and
        lookup/geometry validation records.

    Raises:
        RuntimeError or DataValidationError: If any required artifact cannot be
            acquired or validated.  Errors are propagated, never hidden.
    """
    month_list = sorted(set(int(month) for month in months))
    if not month_list or any(month not in range(1, 13) for month in month_list):
        raise ValueError(f"months must contain values from 1 through 12, got {month_list}")
    for directory in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    trip_paths = [RAW_DIR / f"yellow_tripdata_{year}-{month:02d}.parquet" for month in month_list]
    trip_urls = [trip_url(year, month) for month in month_list]
    if download:
        for path, url in zip(trip_paths, trip_urls):
            download_file(
                url,
                path,
                validator=lambda candidate, source_url=url: validate_parquet_file(candidate, source_url),
            )

    lookup_path = RAW_DIR / "taxi_zone_lookup.csv"
    if download:
        download_file(LOOKUP_URL, lookup_path, validator=validate_lookup_table)
    lookup_record = validate_lookup_table(lookup_path)

    geometry_zip_path = RAW_DIR / "taxi_zones.zip"
    if download:
        download_file(GEOMETRY_URL, geometry_zip_path, validator=_validate_zip)
    geometry_record = validate_geometry(geometry_zip_path, lookup_record["spatial_location_ids"])

    dictionary_path = DOCS_DIR / "data_dictionary_trip_records_yellow.pdf"
    if download:
        download_file(DATA_DICTIONARY_URL, dictionary_path, validator=_validate_pdf)
    dictionary_record = _validate_pdf(dictionary_path)
    monthly_records = validate_trip_files(trip_paths, trip_urls)
    total_rows = sum(int(record["row_count"]) for record in monthly_records)
    total_raw_bytes = _directory_size(RAW_DIR)
    schema_signatures = {record["filename"]: record["schema_signature"] for record in monthly_records}
    schema_differences = {
        record["filename"]: record["schema_difference"]
        for record in monthly_records
        if not record["schema_compatible"]
    }

    environment_record = collect_environment_report(PROJECT_ROOT)
    inventory_path = RESULTS_DIR / "data_inventory.csv"
    inventory_columns = [
        "filename",
        "source_url",
        "size_bytes",
        "sha256",
        "row_count",
        "column_count",
        "columns",
        "data_types",
        "schema_compatible",
        "schema_difference",
        "min_pickup_datetime",
        "max_pickup_datetime",
        "expected_year",
        "observed_years_in_bounds",
        "pickup_date_range_warning",
        "validation_status",
    ]
    inventory_rows = []
    for record in monthly_records:
        inventory_rows.append(
            {
                key: json.dumps(record[key], sort_keys=True, default=_json_default)
                if key in {"columns", "data_types", "schema_difference", "observed_years_in_bounds"}
                else record.get(key)
                for key in inventory_columns
            }
        )
    with inventory_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=inventory_columns)
        writer.writeheader()
        writer.writerows(inventory_rows)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "NYC Taxi - Urban Mobility Intelligence",
        "sprint": "Sprint 1 - Environment and Data Acquisition",
        "year": year,
        "months_validated": month_list,
        "source_page": TLC_SOURCE_PAGE,
        "sources": {
            "yellow_trip_records": trip_urls,
            "taxi_zone_lookup": LOOKUP_URL,
            "taxi_zone_geometry": GEOMETRY_URL,
            "yellow_data_dictionary": DATA_DICTIONARY_URL,
        },
        "monthly_trip_records": monthly_records,
        "total_trip_rows": total_rows,
        "raw_directory_size_bytes": total_raw_bytes,
        "raw_directory_size_gib": total_raw_bytes / 1024**3,
        "schema_signatures": schema_signatures,
        "schema_differences": schema_differences,
        "date_range_warnings": {
            record["filename"]: record["pickup_date_range_warning"]
            for record in monthly_records
            if record["pickup_date_range_warning"] is not None
        },
        "lookup_validation": {key: value for key, value in lookup_record.items() if key != "location_ids"},
        "geometry_validation": geometry_record,
        "data_dictionary": dictionary_record,
        "environment_report": str(RESULTS_DIR / "environment_report.json"),
        "inventory_report": str(inventory_path),
    }
    write_json(RESULTS_DIR / "data_manifest.json", manifest)
    write_json(RESULTS_DIR / "environment_report.json", environment_record)
    return {
        "manifest_path": str(RESULTS_DIR / "data_manifest.json"),
        "inventory_path": str(inventory_path),
        "environment_report_path": str(RESULTS_DIR / "environment_report.json"),
        "monthly_records": monthly_records,
        "total_trip_rows": total_rows,
        "raw_directory_size_bytes": total_raw_bytes,
        "lookup_validation": lookup_record,
        "geometry_validation": geometry_record,
        "schema_differences": schema_differences,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the explicit smoke-test or full-download command-line mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Download and validate January only.")
    mode.add_argument("--full", action="store_true", help="Download and validate all twelve months.")
    parser.add_argument(
        "--validate-existing",
        action="store_true",
        help="Validate selected local files without downloading; use with either mode.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected acquisition mode and return a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    months = [1] if args.smoke_test else list(range(1, 13))
    try:
        summary = run_acquisition_validation(
            months=months,
            download=not args.validate_existing,
        )
    except Exception as error:
        LOGGER.error("Acquisition-validation failed: %s", error)
        return 1
    print(json.dumps({
        "status": "PASS",
        "months": months,
        "total_trip_rows": summary["total_trip_rows"],
        "raw_directory_size_bytes": summary["raw_directory_size_bytes"],
        "manifest": summary["manifest_path"],
        "inventory": summary["inventory_path"],
        "environment_report": summary["environment_report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
