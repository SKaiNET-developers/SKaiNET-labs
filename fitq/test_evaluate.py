"""Offline tests. No CUDA, downloads or FITQ installation required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        mock = patch.object(evaluate, "run", side_effect=self.fake)
        self.calls = mock.start()
        self.addCleanup(mock.stop)

    def fake(self, *args):
        if args[1] == "convert":
            out = args[3]
            out.mkdir()
            (out / "fitq_manifest.json").write_text("{}")
            (out / "model.safetensors").write_bytes(b"1234")
        elif args[1] in ("eval", "eval-compare"):
            self.assertEqual(args[-2], "--out")
            args[-1].write_text('{"score": 1}')

    def commands(self, name):
        return [c.args for c in self.calls.call_args_list if c.args[1] == name]

    def test_matrix_and_resume(self):
        evaluate.experiment(self.root, "model", False)
        self.assertEqual(len(self.commands("convert")), 2)
        self.assertEqual(len(self.commands("eval-compare")), 4)
        self.assertEqual([(c[3].name, c[c.index("--activation")+1])
                          for c in self.commands("eval")],
                         [("w3", "a16"), ("w3", "a8"), ("w4", "a16"), ("w4", "a8")])
        data = json.loads((self.root / "results.json").read_text())
        self.assertEqual(data["w3"]["storage_bpw"], 32/1720574976)
        self.calls.reset_mock()
        (self.root / "w4a8.json").write_text("broken")
        evaluate.experiment(self.root, "model", False)
        self.assertFalse(self.commands("convert"))
        self.assertEqual(len(self.commands("eval")), 1)
        self.assertEqual(self.commands("eval")[0][-1].name, "w4a8.partial.json")

    def test_smoke_and_changed_weights(self):
        evaluate.experiment(self.root, "model", True)
        self.assertEqual(len(self.commands("convert")), 1)
        self.assertIn("--rows", self.commands("eval")[0])
        (self.root / "w3/model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
            evaluate.experiment(self.root, "model", True)

    def test_interrupted_evaluation(self):
        def interrupt(*args):
            if args[1] == "eval":
                args[-1].write_text("{")
                raise InterruptedError
            self.fake(*args)
        self.calls.side_effect = interrupt
        with self.assertRaises(InterruptedError):
            evaluate.experiment(self.root, "model", True)
        self.assertFalse((self.root / "w3a16.json").exists())
        self.calls.side_effect = self.fake
        evaluate.experiment(self.root, "model", True)
        self.assertEqual(len(self.commands("convert")), 1)
        self.assertTrue((self.root / "w3a16.json").exists())


class DependencyTest(unittest.TestCase):
    warning = "nvidia-cusparselt-cu13 0.8.1 is not supported on this platform"

    def check(self, machine, output):
        result = evaluate.subprocess.CompletedProcess(["pip", "check"], 1, output)
        with patch.object(evaluate.platform, "machine", return_value=machine), \
                patch.object(evaluate.subprocess, "run", return_value=result), \
                patch.object(evaluate, "run") as verify:
            evaluate.check_dependencies()
            verify.assert_called_once()
            compile(verify.call_args.args[2], "<library check>", "exec")

    def test_arm_requires_library_check(self):
        self.check("aarch64", self.warning)

    def test_other_errors_remain_fatal(self):
        for machine, message in [("x86_64", self.warning),
                                 ("aarch64", self.warning + "\nmissing dependency")]:
            with self.assertRaises(evaluate.subprocess.CalledProcessError):
                self.check(machine, message)


class ResultDirectoryTest(unittest.TestCase):
    def test_isolation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy = base / "smoke"
            legacy.mkdir()
            old = legacy / "environment.json"
            old.write_text('{"script":"old"}')
            choose = evaluate.result_directory
            meta = {"script": "new", "packages": ["a"]}
            root = choose(base, "smoke", meta)
            self.assertEqual(root, choose(base, "smoke", meta))
            self.assertNotEqual(root, choose(base, "full", meta))
            for change in ({"script": "other"}, {"packages": ["b"]}):
                self.assertNotEqual(root, choose(base, "smoke", {**meta, **change}))
            self.assertEqual(old.read_text(), '{"script":"old"}')
            (root / "environment.json").write_text("{}")
            with self.assertRaises(SystemExit):
                choose(base, "smoke", meta)
