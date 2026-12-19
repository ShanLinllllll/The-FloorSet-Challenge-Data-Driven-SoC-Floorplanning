"""Regression coverage for default selection, split integrity and output safety."""

from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gnn_pilot.checkpoints import load_default_checkpoint
from experiment_artifacts import comparison_output, sha256, write_new_json
import prepare_gnn_full_dataset as dataset


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / ".cache/tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to(parent.resolve())
        self.addCleanup(self.temporary.cleanup)

    def select(self, name, data):
        path = self.root / name / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        (path.parent / "result.json").write_text(json.dumps({"checkpoint_sha256": digest}))
        spec = {
            "schema_version": 1,
            "checkpoint": str(path.relative_to(self.root)),
            "checkpoint_sha256": digest,
        }
        (self.root / "config").mkdir(exist_ok=True)
        (self.root / "config/gnn_default.json").write_text(json.dumps(spec))
        return path

    def test_switching_default_only_changes_selection(self):
        source = (ROOT / "gnn_optimizer.py").read_bytes()
        first = self.select("run_30", b"checkpoint A")
        self.assertEqual(load_default_checkpoint(self.root)[0], first)
        second = self.select("run_48", b"checkpoint B")
        self.assertEqual(load_default_checkpoint(self.root)[0], second)
        self.assertEqual((ROOT / "gnn_optimizer.py").read_bytes(), source)

    def test_default_rejects_checkpoint_or_completion_mismatch(self):
        path = self.select("model", b"valid checkpoint")
        path.write_bytes(b"replaced checkpoint")
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_default_checkpoint(self.root)
        path = self.select("model", b"valid checkpoint")
        (path.parent / "result.json").write_text(json.dumps({"checkpoint_sha256": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_default_checkpoint(self.root)

    def frozen_split(self):
        source = self.root / "source.th"
        source.write_bytes(b"frozen")
        entry = {
            "source": source.name,
            "source_sha256": sha256(source),
            "input_digests_sha256": dataset.digest_of(["one"]),
            "samples": 1,
            "blocks": 21,
            "cache": "development_000.pt",
        }
        return {"splits": {"development": [entry], "holdout": []}}

    def test_split_rejects_modified_source_before_loading(self):
        frozen = self.frozen_split()
        (self.root / "source.th").write_bytes(b"modified")
        with (
            patch.object(dataset, "ROOT", self.root),
            self.assertRaisesRegex(ValueError, "Source changed"),
        ):
            dataset.prepare_development_holdout(self.root, frozen, set())

    def test_split_rejects_changed_input_fingerprint(self):
        encoded = (21, [{"sample_id": 0}], ["changed"], [], [], None)
        with (
            patch.object(dataset, "ROOT", self.root),
            patch.object(dataset, "encode_source", return_value=encoded),
            self.assertRaisesRegex(ValueError, "Input fingerprints changed"),
        ):
            dataset.prepare_development_holdout(self.root, self.frozen_split(), set())

    def test_split_validates_existing_cache_on_resume(self):
        frozen = self.frozen_split()
        graph = {"sample_id": 0, "features": dataset.torch.tensor([1.0])}
        encoded = (21, [graph], ["one"], [], [], None)
        with (
            patch.object(dataset, "ROOT", self.root),
            patch.object(dataset, "encode_source", return_value=encoded),
        ):
            original = dataset.prepare_development_holdout(self.root, frozen, set())
            self.assertEqual(original[2], {"one"})
            self.assertEqual(
                dataset.prepare_development_holdout(self.root, frozen, set()), original
            )
            graph["sample_id"] = 1
            with self.assertRaisesRegex(ValueError, "Sample order changed"):
                dataset.prepare_development_holdout(self.root, frozen, set())

    def test_automatic_runs_get_distinct_directories(self):
        with comparison_output(root=self.root) as first:
            write_new_json(first, {"run": 1})
        with comparison_output(root=self.root) as second:
            write_new_json(second, {"run": 2})
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(json.loads(first.read_text()), {"run": 1})

    def test_existing_result_and_plot_are_preserved(self):
        for filename in ("validation.json", "comparison_021.png"):
            folder = self.root / filename.replace(".", "_")
            folder.mkdir()
            original = folder / filename
            original.write_bytes(b"existing artifact")
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                with comparison_output(folder / "validation.json", self.root):
                    self.fail("Occupied directory was accepted")
            self.assertEqual(original.read_bytes(), b"existing artifact")
            self.assertFalse((folder / ".comparison.lock").exists())

    def test_active_reservation_blocks_another_writer(self):
        target = self.root / "run/validation.json"
        with comparison_output(target, self.root):
            with self.assertRaisesRegex(FileExistsError, "already reserved"):
                with comparison_output(target, self.root):
                    self.fail("Second writer was accepted")
            self.assertTrue((target.parent / ".comparison.lock").exists())
        self.assertFalse((target.parent / ".comparison.lock").exists())

    def test_result_commit_cannot_replace_an_external_file(self):
        target = self.root / "result.json"
        target.write_text("existing result")
        with self.assertRaises(FileExistsError):
            write_new_json(target, {"new": "result"})
        self.assertEqual(target.read_text(), "existing result")


if __name__ == "__main__":
    unittest.main(verbosity=2)
