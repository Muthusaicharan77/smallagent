"""Pi-side tests for rendering per-run Kaggle notebooks and kernel metadata."""
import json
import unittest
from pathlib import Path

from smallagent.kaggle_push import kernel_metadata, render_notebook

TEMPLATE = json.loads((Path(__file__).resolve().parent.parent / "notebooks" / "stage.ipynb").read_text())


class RenderTest(unittest.TestCase):
    def test_render_sets_parameters_cell(self):
        nb = render_notebook(TEMPLATE, {"COMMIT": "abc123", "STAGE": "pilot", "ARGS": "--x 1",
                                        "INPUTS": ["/kaggle/input/smallagent-data"], "SETUP_ONLY": False})
        ns: dict = {}
        exec("".join(nb["cells"][0]["source"]), ns)
        self.assertEqual((ns["COMMIT"], ns["STAGE"], ns["ARGS"]), ("abc123", "pilot", "--x 1"))
        self.assertEqual(ns["INPUTS"], ["/kaggle/input/smallagent-data"])
        self.assertIs(ns["SETUP_ONLY"], False)
        self.assertEqual(nb["cells"][1:], TEMPLATE["cells"][1:])

    def test_render_rejects_unknown_parameter(self):
        with self.assertRaises(KeyError):
            render_notebook(TEMPLATE, {"COMMIT": "a", "STAGE": "s", "ARGS": "", "INPUTS": [],
                                       "SETUP_ONLY": False, "TOKEN": "x"})

    def test_kernel_metadata_private_gpu_internet(self):
        md = kernel_metadata("arrydauror", "smallagent-pilot", gpu=True,
                             kernel_sources=["arrydauror/smallagent-doctor"])
        self.assertEqual(md["id"], "arrydauror/smallagent-pilot")
        self.assertEqual(md["title"], "smallagent-pilot")
        self.assertEqual(md["code_file"], "smallagent-pilot.ipynb")
        self.assertEqual((md["is_private"], md["enable_gpu"], md["enable_internet"]), ("true", "true", "true"))
        self.assertEqual(md["machine_shape"], "NvidiaTeslaT4")
        self.assertEqual(md["kernel_sources"], ["arrydauror/smallagent-doctor"])

    def test_kernel_metadata_cpu(self):
        md = kernel_metadata("arrydauror", "smallagent-data-toolace", gpu=False)
        self.assertEqual((md["enable_gpu"], md["machine_shape"]), ("false", ""))


if __name__ == "__main__":
    unittest.main()
