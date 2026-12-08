"""Verify offline training resources and installed package versions."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from llm_project.training import sha256_file


MANIFEST_FORMAT = "llm-project-offline-manifest"
MANIFEST_VERSION = 1


def check_offline_readiness(manifest_path: str | Path) -> dict[str, Any]:
    """Check local resources and package pins without making network requests."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError("unrecognized offline manifest format")
    if manifest.get("format_version") != MANIFEST_VERSION:
        raise ValueError("unsupported offline manifest version")

    resources = []
    missing_resources = []
    resource_integrity_errors = []
    for requirement in manifest.get("resources", []):
        relative_path = Path(requirement["path"])
        path = (
            relative_path
            if relative_path.is_absolute()
            else manifest_path.parent / relative_path
        )
        required = requirement.get("required", True)
        result = {
            "name": requirement["name"],
            "path": str(path.resolve()),
            "required": required,
            "present": path.is_file(),
            "expected_sha256": requirement.get("sha256"),
        }
        if path.is_file():
            actual_hash = sha256_file(path)
            expected_hash = requirement.get("sha256")
            result["sha256"] = actual_hash
            result["integrity_ok"] = (
                expected_hash is None or actual_hash == expected_hash
            )
        else:
            result["integrity_ok"] = False

        if required and not result["present"]:
            missing_resources.append(result)
        elif required and not result["integrity_ok"]:
            resource_integrity_errors.append(result)
        resources.append(result)

    packages = []
    missing_packages = []
    package_version_mismatches = []
    for package, expected_version in manifest.get("packages", {}).items():
        try:
            actual_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual_version = None
        result = {
            "name": package,
            "expected_version": expected_version,
            "installed_version": actual_version,
            "available": actual_version is not None,
            "version_ok": actual_version == expected_version,
        }
        if actual_version is None:
            missing_packages.append(result)
        elif not result["version_ok"]:
            package_version_mismatches.append(result)
        packages.append(result)

    return {
        "ready": (
            not missing_resources
            and not resource_integrity_errors
            and not missing_packages
            and not package_version_mismatches
        ),
        "manifest": str(manifest_path),
        "resources": resources,
        "missing_resources": missing_resources,
        "resource_integrity_errors": resource_integrity_errors,
        "packages": packages,
        "missing_packages": missing_packages,
        "package_version_mismatches": package_version_mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    result = check_offline_readiness(args.manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
