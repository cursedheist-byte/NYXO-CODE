"""Versioned dataset provenance manifests for Phase 4."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ManifestValidationError(ValueError):
    """Raised when a manifest cannot authorize a data-processing run."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def manifest_hash(manifest: "DatasetManifest") -> str:
    return hashlib.sha256(_canonical_json(manifest.to_dict()).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LicenseRecord:
    record_id: str
    name: str
    version: str
    locator: str
    rights_status: str
    commercial_training_permitted: bool | None
    modification_permitted: bool | None
    redistribution_permitted: bool | None
    restrictions: tuple[str, ...]
    review_status: str

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "LicenseRecord":
        return cls(
            record_id=str(values.get("record_id", "")),
            name=str(values.get("name", "")),
            version=str(values.get("version", "")),
            locator=str(values.get("locator", "")),
            rights_status=str(values.get("rights_status", "")),
            commercial_training_permitted=values.get("commercial_training_permitted"),
            modification_permitted=values.get("modification_permitted"),
            redistribution_permitted=values.get("redistribution_permitted"),
            restrictions=tuple(values.get("restrictions", ())),
            review_status=str(values.get("review_status", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"restrictions": list(self.restrictions)}

    def validate(self) -> None:
        required = {
            "record_id": self.record_id,
            "name": self.name,
            "version": self.version,
            "locator": self.locator,
            "rights_status": self.rights_status,
            "review_status": self.review_status,
        }
        missing = [key for key, value in required.items() if not value.strip()]
        if missing:
            raise ManifestValidationError(f"License record is missing: {', '.join(missing)}")
        if self.review_status == "approved" and self.rights_status in {"unknown", "ambiguous"}:
            raise ManifestValidationError(
                f"Approved license {self.record_id!r} has ambiguous rights status"
            )


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    source_name: str
    source_locator: str
    snapshot_or_version: str
    acquisition_timestamp: str
    license_record_id: str
    content_hash: str
    file_or_sample_count: int
    language_or_modality: tuple[str, ...]
    preprocessing_version: str
    privacy_review_status: str
    inclusion_or_exclusion_reason: str
    owner_approval_reference: str
    status: str = "approved"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SourceRecord":
        return cls(
            source_id=str(values.get("source_id", "")),
            source_name=str(values.get("source_name", "")),
            source_locator=str(values.get("source_locator", "")),
            snapshot_or_version=str(values.get("snapshot_or_version", "")),
            acquisition_timestamp=str(values.get("acquisition_timestamp", "")),
            license_record_id=str(values.get("license_record_id", "")),
            content_hash=str(values.get("content_hash", "")),
            file_or_sample_count=int(values.get("file_or_sample_count", -1)),
            language_or_modality=tuple(values.get("language_or_modality", ())),
            preprocessing_version=str(values.get("preprocessing_version", "")),
            privacy_review_status=str(values.get("privacy_review_status", "")),
            inclusion_or_exclusion_reason=str(values.get("inclusion_or_exclusion_reason", "")),
            owner_approval_reference=str(values.get("owner_approval_reference", "")),
            status=str(values.get("status", "approved")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"language_or_modality": list(self.language_or_modality)}

    def validate(self, license_record: LicenseRecord, require_approved: bool = True) -> None:
        fields = {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "source_locator": self.source_locator,
            "snapshot_or_version": self.snapshot_or_version,
            "acquisition_timestamp": self.acquisition_timestamp,
            "license_record_id": self.license_record_id,
            "content_hash": self.content_hash,
            "preprocessing_version": self.preprocessing_version,
            "privacy_review_status": self.privacy_review_status,
            "inclusion_or_exclusion_reason": self.inclusion_or_exclusion_reason,
            "owner_approval_reference": self.owner_approval_reference,
        }
        missing = [key for key, value in fields.items() if not value.strip()]
        if missing:
            raise ManifestValidationError(
                f"Source {self.source_id or '<unknown>'!r} is missing: {', '.join(missing)}"
            )
        if self.file_or_sample_count < 1:
            raise ManifestValidationError(f"Source {self.source_id!r} has no sample count")
        if len(self.content_hash) != 64 or any(
            character not in "0123456789abcdef" for character in self.content_hash.lower()
        ):
            raise ManifestValidationError(f"Source {self.source_id!r} has an invalid SHA-256 hash")
        try:
            datetime.fromisoformat(self.acquisition_timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ManifestValidationError(
                f"Source {self.source_id!r} has an invalid acquisition timestamp"
            ) from exc
        if not self.language_or_modality:
            raise ManifestValidationError(f"Source {self.source_id!r} has no language/modality metadata")
        if require_approved:
            if self.status != "approved":
                raise ManifestValidationError(f"Source {self.source_id!r} is not approved")
            if self.privacy_review_status != "approved":
                raise ManifestValidationError(
                    f"Source {self.source_id!r} has not passed privacy review"
                )
            if license_record.review_status != "approved":
                raise ManifestValidationError(
                    f"License {license_record.record_id!r} has not passed review"
                )


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: int
    manifest_id: str
    dataset_version: str
    created_at: str
    purpose: str
    preprocessing_version: str
    owner_approval_reference: str
    approved_for_training: bool
    license_records: tuple[LicenseRecord, ...]
    sources: tuple[SourceRecord, ...]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DatasetManifest":
        return cls(
            schema_version=int(values.get("schema_version", 0)),
            manifest_id=str(values.get("manifest_id", "")),
            dataset_version=str(values.get("dataset_version", "")),
            created_at=str(values.get("created_at", "")),
            purpose=str(values.get("purpose", "")),
            preprocessing_version=str(values.get("preprocessing_version", "")),
            owner_approval_reference=str(values.get("owner_approval_reference", "")),
            approved_for_training=bool(values.get("approved_for_training", False)),
            license_records=tuple(LicenseRecord.from_dict(item) for item in values.get("license_records", ())),
            sources=tuple(SourceRecord.from_dict(item) for item in values.get("sources", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "dataset_version": self.dataset_version,
            "created_at": self.created_at,
            "purpose": self.purpose,
            "preprocessing_version": self.preprocessing_version,
            "owner_approval_reference": self.owner_approval_reference,
            "approved_for_training": self.approved_for_training,
            "license_records": [item.to_dict() for item in self.license_records],
            "sources": [item.to_dict() for item in self.sources],
        }

    def validate(self, require_approved: bool = True) -> None:
        if self.schema_version != 1:
            raise ManifestValidationError(f"Unsupported manifest schema version: {self.schema_version}")
        required = {
            "manifest_id": self.manifest_id,
            "dataset_version": self.dataset_version,
            "created_at": self.created_at,
            "purpose": self.purpose,
            "preprocessing_version": self.preprocessing_version,
            "owner_approval_reference": self.owner_approval_reference,
        }
        missing = [key for key, value in required.items() if not value.strip()]
        if missing:
            raise ManifestValidationError(f"Manifest is missing: {', '.join(missing)}")
        if not self.license_records:
            raise ManifestValidationError("Manifest must contain at least one license record")
        if not self.sources:
            raise ManifestValidationError("Manifest must contain at least one source")
        licenses = {record.record_id: record for record in self.license_records}
        if len(licenses) != len(self.license_records):
            raise ManifestValidationError("Manifest contains duplicate license record IDs")
        sources = {source.source_id: source for source in self.sources}
        if len(sources) != len(self.sources):
            raise ManifestValidationError("Manifest contains duplicate source IDs")
        for record in self.license_records:
            record.validate()
        for source in self.sources:
            license_record = licenses.get(source.license_record_id)
            if license_record is None:
                raise ManifestValidationError(
                    f"Source {source.source_id!r} references unknown license {source.license_record_id!r}"
                )
            source.validate(license_record, require_approved=require_approved)
        if require_approved and not self.approved_for_training:
            raise ManifestValidationError("Manifest is not approved for training")

    def source(self, source_id: str) -> SourceRecord:
        for source in self.sources:
            if source.source_id == source_id:
                return source
        raise KeyError(f"Unknown source ID: {source_id}")

    def verify_sources(self, project_root: str | Path) -> None:
        self.validate(require_approved=True)
        root = Path(project_root).resolve()
        for source in self.sources:
            path = (root / source.source_locator).resolve()
            if not path.is_file():
                raise ManifestValidationError(f"Manifest source does not exist: {source.source_locator}")
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ManifestValidationError(
                    f"Manifest source escapes project root: {source.source_locator}"
                ) from exc
            actual_hash = file_sha256(path)
            if actual_hash != source.content_hash:
                raise ManifestValidationError(
                    f"Source hash mismatch for {source.source_id!r}: expected {source.content_hash}, got {actual_hash}"
                )

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "DatasetManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
