import hashlib
import importlib.metadata
import json
import tempfile
import unittest
from pathlib import Path

from llm_project.offline import check_offline_readiness


class OfflineReadinessTests(unittest.TestCase):
    def test_checks_local_hashes_and_exact_package_versions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            resource = root / "data.txt"
            resource.write_text("offline data\n", encoding="utf-8")
            expected_hash = hashlib.sha256(resource.read_bytes()).hexdigest()
            manifest = {
                "format": "llm-project-offline-manifest",
                "format_version": 1,
                "resources": [
                    {
                        "name": "training data",
                        "path": "data.txt",
                        "sha256": expected_hash,
                    }
                ],
                "packages": {
                    "numpy": importlib.metadata.version("numpy"),
                },
            }
            manifest_path = root / "offline_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            result = check_offline_readiness(manifest_path)

            self.assertTrue(result["ready"])
            self.assertEqual(result["resources"][0]["sha256"], expected_hash)

    def test_reports_missing_resources_and_package_version_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            resource = root / "tampered.txt"
            resource.write_text("changed contents", encoding="utf-8")
            manifest_path = root / "offline_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "format": "llm-project-offline-manifest",
                        "format_version": 1,
                        "resources": [
                            {
                                "name": "tampered resource",
                                "path": "tampered.txt",
                                "sha256": "incorrect-hash",
                            },
                            {
                                "name": "token cache",
                                "path": "missing.pt",
                                "sha256": "wrong",
                            }
                        ],
                        "packages": {
                            "numpy": "0.0-version-mismatch",
                            "missing-package": "1.0",
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = check_offline_readiness(manifest_path)

            self.assertFalse(result["ready"])
            self.assertEqual(
                result["missing_resources"][0]["name"],
                "token cache",
            )
            self.assertEqual(
                result["resource_integrity_errors"][0]["name"],
                "tampered resource",
            )
            self.assertEqual(
                result["package_version_mismatches"][0]["name"],
                "numpy",
            )
            self.assertEqual(
                result["missing_packages"][0]["name"],
                "missing-package",
            )


if __name__ == "__main__":
    unittest.main()
