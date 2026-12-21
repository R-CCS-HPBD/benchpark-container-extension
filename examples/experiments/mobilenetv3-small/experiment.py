# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

from benchpark.directives import variant
from benchpark.experiment import Experiment
from benchpark.programming_model import ProgrammingModel, ProgrammingModelType


class Mobilenetv3Small(Experiment, ProgrammingModel(ProgrammingModelType.Mpionly)):
    variant("workload", default="cpu", values=("cpu",), description="Single process CPU example")
    variant("repeats", default="10", values=int, description="Measured iterations, 1 to 100")

    def get_extension_settings(self):
        artifacts = [
            {"name": "runner", "kind": "script", "source": "resources/app/run.py", "target": "/bench/run.py"},
            {"name": "result", "kind": "result", "target": "/results"},
        ]
        assets = Path(self.spec.experiment_source_root) / "resources/app/inputs.json"
        artifacts.extend(json.loads(assets.read_text()))
        return {"container": {
            "schema_version": 3,
            "benchmark_recipe": "resources/container/recipes/cpu.yaml",
            "setup": {"offline": False, "timeout_seconds": 3600},
            "executables": ["run"],
            "artifacts": artifacts,
            "variables": ["repeats"],
            "environment": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            "timeout_seconds": 300,
        }}

    def compute_applications_section(self):
        self.name = "mobilenetv3-small"
        for key in ["repeats"]:
            self.add_experiment_variable(key, self.spec.variants[key][0], named=True)
        for key in ("n_nodes", "n_ranks", "processes_per_node", "n_threads_per_proc"):
            self.add_experiment_variable(key, 1, named=False)
        self.set_required_variables(n_resources="1", process_problem_size="1", total_problem_size="1")

    def compute_package_section(self):
        raise ValueError("Select +container for this CPU example")
