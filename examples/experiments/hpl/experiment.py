# SPDX-License-Identifier: Apache-2.0
"""Container implementation of NVIDIA HPL.

This definition is intentionally separate from upstream Benchpark's
Native/Spack HPL implementation.  The logical benchmark name remains "hpl";
+container selects this implementation through the repository provider.
"""

from benchpark.directives import variant
from benchpark.experiment import Experiment
from benchpark.programming_model import ProgrammingModel, ProgrammingModelType


class Hpl(Experiment, ProgrammingModel(ProgrammingModelType.Cuda)):

    variant("provisioning", default="recipe", values=("recipe",), description="Pinned NVIDIA HPC Benchmarks")

    variant(
        "workload",
        default="smoke",
        values=("smoke",),
        description="Container HPL workload.",
    )

    variant(
        "n",
        default="4096",
        values=int,
        description="HPL matrix dimension N.",
    )

    variant(
        "nb",
        default="256",
        values=int,
        description="HPL block size NB.",
    )

    variant(
        "p",
        default="1",
        values=int,
        description="HPL process-grid rows.",
    )

    variant(
        "q",
        default="1",
        values=int,
        description="HPL process-grid columns.",
    )

    variant(
        "gpu_affinity",
        default="0",
        values=str,
        description="GPU affinity passed to NVIDIA hpl.sh.",
    )

    def get_extension_settings(self):
        # This workload always emits one MPI rank. Reject invalid requests
        # before creating an experiment or provisioning the image.
        n, nb, p, q = (int(self.spec.variants[key][0]) for key in ("n", "nb", "p", "q"))
        if min(n, nb, p, q) < 1:
            raise ValueError("HPL smoke requires positive N, NB, P and Q")
        if p * q != 1:
            raise ValueError("HPL smoke requires P*Q=1")
        return {
            "container": {
                "schema_version": 3,
                "gpu_count": 1,
                "benchmark_recipe": "resources/container/recipes/smoke.yaml",
                "setup": {"offline": False, "timeout_seconds": 3600},
                "executables": ["hpl"],

                "variables": [
                    "n",
                    "nb",
                    "p",
                    "q",
                    "gpu_affinity",
                    "accelerator_backend",
                ],

                "artifacts": [
                    {
                        "name": "hpl-runner",
                        "kind": "script",
                        "source": "resources/app/run_hpl.sh",
                        "target": "/bench/run_hpl.sh",
                    },
                    {
                        "name": "result",
                        "kind": "result",
                        "target": "/results",
                    },
                ],

                "environment": {
                    "OMP_NUM_THREADS": "1",
                },

                "timeout_seconds": 1800,
            }
        }

    def compute_applications_section(self):
        self.name = "hpl"

        self.add_experiment_variable(
            "n", self.spec.variants["n"][0], named=True
        )
        self.add_experiment_variable(
            "nb", self.spec.variants["nb"][0], named=True
        )
        self.add_experiment_variable(
            "p", self.spec.variants["p"][0], named=True
        )
        self.add_experiment_variable(
            "q", self.spec.variants["q"][0], named=True
        )
        self.add_experiment_variable(
            "gpu_affinity",
            self.spec.variants["gpu_affinity"][0],
            named=False,
        )

        self.add_experiment_variable(
            "accelerator_backend",
            "cuda",
            named=True,
        )

        # Initial validation target is one GPU / one process.
        # Multi-GPU MPI execution is added after this smoke path is proven.
        self.add_experiment_variable("n_nodes", 1, named=False)
        self.add_experiment_variable("n_ranks", 1, named=False)
        self.add_experiment_variable("n_accelerators", 1, named=False)
        self.add_experiment_variable("accelerators_per_node", 1, named=False)
        self.add_experiment_variable(
            "processes_per_node", 1, named=False
        )

        self.set_required_variables(
            n_resources="1",
            process_problem_size="{n}",
            total_problem_size="{n}",
        )

    def compute_package_section(self):
        # Container execution uses the existing user-managed software provider.
        # Keep the normal Benchpark Experiment/Application split.
        self.add_package_spec(self.name, ["hpl"])
