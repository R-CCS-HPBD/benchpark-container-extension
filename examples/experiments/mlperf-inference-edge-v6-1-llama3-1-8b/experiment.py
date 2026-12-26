# SPDX-License-Identifier: Apache-2.0
"""MLPerf Inference Edge v6.1 Llama318b. ED-06 is Offline only."""
from pathlib import Path

from benchpark.directives import variant
from benchpark.experiment import Experiment
from benchpark.programming_model import ProgrammingModel, ProgrammingModelType


class MlperfInferenceEdgeV61Llama318b(Experiment, ProgrammingModel(ProgrammingModelType.Cuda,
                                                                  ProgrammingModelType.Rocm)):
    variant("workload", default="offline", values=("offline",), description="Edge summarization")
    variant("scenario", default="Offline", values=("Offline",), description="LoadGen scenario")
    variant("provisioning", default="recipe", values=("recipe",), description="Fixed Llama318b recipe")
    variant("stack", default="upstream-common", values=("upstream-common",), description="Pinned stack")
    variant("configuration", default="base", values=("base",), description="One GPU, BF16")
    variant("measurement", default="PerformanceOnly", values=("PerformanceOnly",),
            description="LoadGen Offline performance")

    def _mode(self):
        mode = self.spec.variants["exec_mode"][0]
        if mode not in ("test", "perf") or self.spec.variants["measurement"][0] != "PerformanceOnly":
            raise ValueError("Edge Offline supports test and perf in PerformanceOnly")
        # Core applies variable overrides after compute_applications_section.
        # Only exec_mode selects the baked configuration, deadline and count.
        override = self.spec.variable_overrides.get("edge_mode")
        if override is not None and tuple(override) != (mode,):
            raise ValueError(f"edge_mode must match the single exec_mode={mode} selection")
        return mode

    def get_extension_settings(self):
        from benchpark_container.artifact_mapping import load_artifact_mapping

        mode = self._mode()
        root = Path(self.spec.experiment_source_root)
        manifest = root / "resources/inputs/llama31-model.sha256"
        files = {path: digest for digest, path in
                 (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
        revision = "0e9e39f249a16976918f6564b8830bc894c89659"
        digest = "2d1a21eadd8ef7547d2f5fba939a9e1886a22ee926fe3781cb8934d3a01445db"
        artifacts = [
            {"name": "result", "kind": "result", "target": "/results"},
            {"name": "model", "kind": "model", "target": "/assets/model", "revision": revision,
             "acquire": {"type": "huggingface", "repository": "meta-llama/Llama-3.1-8B-Instruct",
                         "revision": revision, "authentication": "hf-token-env", "files": files}},
            {"name": "cnn", "kind": "workload", "target": "/assets/sample_cnn_eval_5000.json",
             "sha256": digest, "acquire": {"type": "https", "sha256": digest,
                "url": "https://inference.mlcommons-storage.org/llama3.1_8b/datasets/sample_cnn_eval_5000.json"}},
        ]
        mapping, _ = load_artifact_mapping()
        model_id = "models:llama3-1-8b-instruct"
        scripts = []
        if model_id in mapping:
            if mapping[model_id].get("revision") != revision:
                raise ValueError("Edge Llama model revision mismatch")
            model = next(a for a in artifacts if a["name"] == "model")
            del model["acquire"]
            model["artifact"] = model_id
            artifacts.append({"name": "manifest", "kind": "config",
                              "source": "resources/inputs/llama31-model.sha256",
                              "target": "/bench/edge/model.sha256"})
            scripts.append("resources/setup/verify-model.sh")
        for key, filename in (("main", "main.py"), ("qsl", "dataset.py"), ("sut", "SUT_VLLM.py"),
                              ("report", "performance.py"),
                              ("settings", "user.conf" if mode == "test" else "measure.conf")):
            artifacts.append({"name": key, "kind": "config" if key == "settings" else "script",
                              "source": "resources/app/offline/" + filename,
                              "target": "/bench/edge/" + filename})
        return {"container": {
            "schema_version": 3, "benchmark_recipe": "resources/container/recipes/offline-source.yaml",
            "gpu_count": 1,
            "executables": ["offline"], "variables": ["edge_mode"], "artifacts": artifacts,
            "setup_scripts": scripts,
            "setup": {"offline": False, "timeout_seconds": 21600},
            "timeout_seconds": 1800 if mode == "test" else 14400,
            "environment": {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                            "TRANSFORMERS_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                            "OMP_NUM_THREADS": "4"},
        }}

    def compute_applications_section(self):
        self.name = "mlperf-inference-edge-v6-1-llama3-1-8b"
        for key, value in (("edge_mode", self._mode()), ("benchmark_id", "mlperf.inference-edge"),
                           ("benchmark_version", "6.1"), ("benchmark_workload", "llama3-1-8b"),
                           ("scenario", "Offline")):
            self.add_experiment_variable(key, value, named=True)
        for key in ("n_nodes", "n_ranks", "processes_per_node", "n_threads_per_proc",
                    "n_accelerators", "accelerators_per_node"):
            self.add_experiment_variable(key, 1, named=False)
        self.set_required_variables(n_resources="{n_ranks}", process_problem_size="1", total_problem_size="1")

    def compute_package_section(self):
        raise ValueError("Edge Llama 3.1 8B requires +container")
