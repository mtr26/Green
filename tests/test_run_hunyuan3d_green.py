import importlib.util
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_hunyuan3d_green.py"


def load_script_module():
    spec = importlib.util.spec_from_file_location("run_hunyuan3d_green", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GreenHunyuanScriptTests(unittest.TestCase):
    def test_declares_masked_and_unmasked_image_sets(self):
        module = load_script_module()

        self.assertEqual(set(module.IMAGE_SETS), {"masked", "unmasked"})
        for model_name, paths in module.IMAGE_SETS.items():
            with self.subTest(model_name=model_name):
                self.assertEqual(set(paths), {"front", "left", "back", "three_quarter_front"})
                for image_path in paths.values():
                    self.assertTrue((ROOT / image_path).exists(), image_path)

    def test_multiview_inputs_use_official_view_keys_only(self):
        module = load_script_module()

        views = module.build_multiview_paths(ROOT, "masked")

        self.assertEqual(set(views), {"front", "left", "back"})
        self.assertTrue(views["front"].name.endswith("front.png"))

    def test_output_paths_are_deterministic(self):
        module = load_script_module()

        paths = module.output_paths(ROOT / "outputs", "unmasked", textured=False)

        self.assertEqual(paths.mesh.name, "green_unmasked_geometry.glb")
        self.assertEqual(paths.preview_dir.name, "unmasked_preprocessed")


if __name__ == "__main__":
    unittest.main()
