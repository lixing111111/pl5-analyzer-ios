import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


class TestPyodideBundlePruner(unittest.TestCase):
    def test_compute_dependency_closure_resolves_transitive_deps(self) -> None:
        from fetch_pyodide_bundle import compute_dependency_closure

        lockfile = {
            "info": {"version": "0.29.5", "python": "3.13.2"},
            "packages": {
                "numpy": {"name": "numpy", "file_name": "numpy.whl", "depends": []},
                "openblas": {"name": "openblas", "file_name": "openblas.zip", "depends": []},
                "scipy": {"name": "scipy", "file_name": "scipy.whl", "depends": ["numpy", "openblas"]},
                "joblib": {"name": "joblib", "file_name": "joblib.whl", "depends": []},
                "scikit-learn": {
                    "name": "scikit-learn",
                    "file_name": "sklearn.whl",
                    "depends": ["scipy", "joblib"],
                },
                "matplotlib": {"name": "matplotlib", "file_name": "mpl.whl", "depends": ["numpy"]},
            },
        }
        keep = compute_dependency_closure(lockfile, ["scikit-learn"])
        self.assertEqual(keep, {"scikit-learn", "scipy", "joblib", "numpy", "openblas"})
        self.assertNotIn("matplotlib", keep)

    def test_prune_lockfile_retains_info_and_selected_packages_only(self) -> None:
        from fetch_pyodide_bundle import prune_lockfile

        lockfile = {
            "info": {"version": "0.29.5", "python": "3.13.2"},
            "packages": {
                "numpy": {"name": "numpy", "file_name": "numpy.whl", "depends": []},
                "matplotlib": {"name": "matplotlib", "file_name": "mpl.whl", "depends": []},
            },
        }
        pruned = prune_lockfile(lockfile, {"numpy"})
        self.assertEqual(pruned["info"], lockfile["info"])
        self.assertEqual(set(pruned["packages"].keys()), {"numpy"})


if __name__ == "__main__":
    unittest.main()
