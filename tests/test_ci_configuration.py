# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Offline regression checks for the shared source/PyPI CI compatibility policy."""

import ast
import json
from pathlib import Path
import shlex
import unittest

from packaging.markers import default_environment
from packaging.requirements import Requirement
import yaml

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = (
    "test_qlib_from_source.yml",
    "test_qlib_from_source_slow.yml",
    "test_qlib_from_pip.yml",
)


class TestCIConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflows = {
            name: yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8")) for name in WORKFLOWS
        }
        cls.constraints = {
            requirement.name: requirement
            for line in (ROOT / ".github/ci/constraints.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
            for requirement in [Requirement(line)]
        }

    def test_constraints_match_package_metadata(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        requirements = list(project["dependencies"])
        for extra in project["optional-dependencies"].values():
            requirements.extend(extra)
        requirements = {req.name: req for req in map(Requirement, requirements)}
        for name, constraint in self.constraints.items():
            with self.subTest(package=name):
                self.assertEqual(constraint.specifier, requirements[name].specifier)
                self.assertEqual(constraint.marker, requirements[name].marker)

    def test_known_bad_versions_are_excluded(self):
        for name, version in (
            ("mlflow", "3.15.1"),
            ("filelock", "3.30.0"),
            ("fastjsonschema", "2.22.0"),
            ("plotly", "7.0.0"),
            ("lxml", "6.1.3"),
            ("osqp", "1.1.3"),
            ("osqp", "0.6.7.post3"),
            ("black", "26.1.0"),
        ):
            with self.subTest(package=name, version=version):
                self.assertNotIn(version, self.constraints[name].specifier)

    def test_compatible_versions_are_allowed(self):
        for name, version in (
            ("mlflow", "2.17.2"),
            ("mlflow", "3.12.0"),
            ("filelock", "3.16.1"),
            ("fastjsonschema", "2.21.2"),
            ("plotly", "6.9.0"),
            ("lxml", "6.1.2"),
            ("osqp", "1.0.5"),
            ("black", "25.12.0"),
        ):
            with self.subTest(package=name, version=version):
                self.assertIn(version, self.constraints[name].specifier)

    def test_platform_bounds_do_not_leak_to_other_environments(self):
        for platform in ("win32", "linux", "darwin"):
            for version in ("3.8", "3.9", "3.10", "3.11", "3.12"):
                env = dict(default_environment(), sys_platform=platform, python_version=version)
                with self.subTest(platform=platform, python=version):
                    self.assertEqual(
                        self.constraints["osqp"].marker.evaluate(env), platform == "win32" and version == "3.8"
                    )
                    self.assertEqual(self.constraints["fastjsonschema"].marker.evaluate(env), version in ("3.8", "3.9"))

    def test_all_pip_subprocesses_inherit_absolute_constraints(self):
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                job = workflow["jobs"]["build"]
                self.assertEqual(job["env"]["PIP_CONSTRAINT"], "${{ github.workspace }}/.github/ci/constraints.txt")
                self.assertEqual(job["env"]["MLFLOW_ALLOW_FILE_STORE"], "true")
                for step in job["steps"]:
                    self.assertNotIn("PIP_CONSTRAINT", step.get("env", {}))

    def test_full_matrix_is_retained_and_failures_are_not_hidden(self):
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                job = workflow["jobs"]["build"]
                self.assertFalse(job["strategy"]["fail-fast"])
                matrix = job["strategy"]["matrix"]
                self.assertEqual(set(matrix["python-version"]), {"3.8", "3.9", "3.10", "3.11", "3.12"})
                self.assertEqual(
                    set(matrix["os"]), {"windows-latest", "ubuntu-24.04", "ubuntu-22.04", "macos-14", "macos-15"}
                )
                self.assertNotIn("exclude", matrix)
                self.assertNotIn("continue-on-error", job)
                for step in job["steps"]:
                    self.assertNotIn("continue-on-error", step)
                    self.assertNotIn("continue_on_error", step.get("with", {}))

    def test_python_environment_is_isolated_before_dependency_installs(self):
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                steps = workflow["jobs"]["build"]["steps"]
                isolation = next(step for step in steps if step["name"] == "Create isolated Python environment")
                command = isolation["run"].strip()
                args = shlex.split(command)
                self.assertEqual(args[:2], ["python", "-c"])
                ast.parse(args[2])
                self.assertIn("venv.create(root, with_pip=True)", args[2])
                self.assertNotIn("system_site_packages=True", args[2])
                self.assertIn("GITHUB_PATH", args[2])
                self.assertIn("GITHUB_ENV", args[2])
                self.assertIn("VIRTUAL_ENV=", args[2])
                setup = next(step for step in steps if "actions/setup-python@" in step.get("uses", ""))
                self.assertLess(steps.index(setup), steps.index(isolation))
                upgrade = next(step for step in steps if step["name"] == "Update pip to the latest version")
                self.assertIn("python -m pip install --upgrade pip", upgrade["run"])
                self.assertLess(steps.index(isolation), steps.index(upgrade))
                for step in steps:
                    command = step.get("run", "") + step.get("with", {}).get("command", "")
                    if "pip install" in command or "make ci-install" in command or "pip check" in command:
                        self.assertLess(steps.index(isolation), steps.index(step), step["name"])
                        if step is not upgrade:
                            self.assertLess(steps.index(upgrade), steps.index(step), step["name"])

    def test_source_dependency_profiles_match_workflow_responsibilities(self):
        for name in ("test_qlib_from_source.yml", "test_qlib_from_source_slow.yml"):
            with self.subTest(workflow=name):
                steps = self.workflows[name]["jobs"]["build"]["steps"]
                install = next(step for step in steps if step["name"] == "Set up Python tools")
                profile = "dev,test,analysis"
                if name == "test_qlib_from_source.yml":
                    profile += ",lint"
                profile += "${{ runner.os == 'Linux' && ',rl' || '' }}"
                if name == "test_qlib_from_source.yml":
                    profile += "${{ matrix.os == 'ubuntu-22.04' && ',docs' || '' }}"
                    docs = next(step for step in steps if step["name"] == "Make html with sphinx")
                    self.assertEqual(docs["if"], "${{ matrix.os == 'ubuntu-22.04' }}")
                self.assertEqual(install["env"]["CI_EXTRAS"], profile)
                self.assertEqual(install["run"].strip(), "make ci-install")
                self.assertNotIn("package", profile)
                native = next(step for step in steps if step["name"] == "Verify neural network test dependencies")
                self.assertNotIn("if", native)
                self.assertIn("import torch", native["run"])
                self.assertIn("import GeneralPTNN", native["run"])
                self.assertIn("import DatasetH, TSDatasetH", native["run"])
                self.assertIn("assert pytorch_classes", native["run"])
                footprint = next(step for step in steps if step["name"] == "Verify non-Linux dependency footprint")
                self.assertEqual(footprint["if"], "${{ runner.os != 'Linux' }}")
                self.assertIn("{'tianshou', 'tensorboard', 'grpcio'}", footprint["run"])
                self.assertIn("assert not unexpected", footprint["run"])
                check = next(step for step in steps if step["name"] == "Verify dependency consistency")
                self.assertLess(steps.index(install), steps.index(native))
                self.assertLess(steps.index(native), steps.index(check))
                self.assertLess(steps.index(footprint), steps.index(check))
                self.assertNotIn("GRPC_PYTHON_BUILD", str(steps))
                self.assertNotIn("PIP_NO_BINARY", str(steps))

    def test_macos_lightgbm_runtime_precedes_model_imports(self):
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                steps = workflow["jobs"]["build"]["steps"]
                preparation = [step for step in steps if step["name"] == "Install Lightgbm for MacOS"]
                self.assertEqual(len(preparation), 1)
                preparation = preparation[0]
                self.assertEqual(preparation["if"], "${{ matrix.os == 'macos-14' || matrix.os == 'macos-15' }}")
                self.assertIn("brew install libomp", preparation["run"])
                consumers = []
                for step in steps:
                    command = step.get("run", "") + step.get("with", {}).get("command", "")
                    if any(
                        marker in command
                        for marker in (
                            "from qlib.contrib.model",
                            "make nbconvert",
                            "python -m pytest",
                            "qrun ",
                            "python qlib/cli/run.py",
                        )
                    ):
                        consumers.append(step)
                self.assertTrue(consumers)
                for step in consumers:
                    self.assertLess(steps.index(preparation), steps.index(step), step["name"])

    def test_source_test_runtime_retains_torch_and_numerical_bounds(self):
        requirements = {
            req.name: req
            for line in (ROOT / ".github/ci/test-requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
            for req in [Requirement(line)]
        }
        self.assertEqual(set(requirements), {"torch", "numpy", "scipy"})
        extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
        previous = {req.name: req for req in map(Requirement, extras["rl"] + extras["docs"])}
        for name, req in requirements.items():
            self.assertEqual(req.specifier, previous[name].specifier)
            self.assertIsNone(req.marker)
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("dev: prerequisite all", makefile)
        self.assertIn("ci-install: prerequisite", makefile)
        self.assertIn('-r .github/ci/test-requirements.txt -e ".[$(CI_EXTRAS)]"', makefile)

    def test_download_retries_are_bounded_and_noninteractive(self):
        for name, workflow in self.workflows.items():
            downloads = [
                step
                for step in workflow["jobs"]["build"]["steps"]
                if "data download" in step["name"].lower() or "downloads dependencies" in step["name"].lower()
            ]
            with self.subTest(workflow=name):
                self.assertTrue(downloads)
                for step in downloads:
                    options = step["with"]
                    self.assertEqual(options["max_attempts"], 5)
                    self.assertEqual(options["retry_wait_seconds"], 60)
                    self.assertEqual(options["timeout_minutes"], 15)
                    self.assertEqual(options["shell"], "bash")
                    commands = options["command"]
                    for line in commands.splitlines():
                        if "qlib_data --" in line or "download_data --" in line:
                            self.assertIn("--delete_old False", line)
                            args = shlex.split(line)
                            self.assertIs(ast.literal_eval(args[args.index("--delete_old") + 1]), False)
                    if len(commands.splitlines()) > 1:
                        self.assertIn("set -euo pipefail", commands)

    def test_downloads_use_explicit_release_archives_without_version_probes(self):
        expected = {
            "test_qlib_from_source.yml": ["v2/qlib_data_simple_cn_1d_latest.zip", "rl_data.zip"],
            "test_qlib_from_source_slow.yml": ["v2/qlib_data_simple_cn_1d_latest.zip"],
            "test_qlib_from_pip.yml": ["v2/qlib_data_cn_1d_latest.zip"],
        }
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                archives = []
                for step in workflow["jobs"]["build"]["steps"]:
                    if (
                        "data download" not in step["name"].lower()
                        and "downloads dependencies" not in step["name"].lower()
                    ):
                        continue
                    for line in step["with"]["command"].splitlines():
                        args = shlex.split(line)
                        self.assertNotIn("qlib_data", args)
                        if "download_data" in args:
                            archives.append(args[args.index("--file_name") + 1])
                            target = args[args.index("--target_dir") + 1]
                            self.assertEqual(
                                target,
                                "tests/.data/rl" if archives[-1] == "rl_data.zip" else "~/.qlib/qlib_data/cn_data",
                            )
                self.assertEqual(archives, expected[name])

    def test_pypi_workflow_does_not_import_the_checkout(self):
        steps = self.workflows["test_qlib_from_pip.yml"]["jobs"]["build"]["steps"]
        for name in ("Downloads dependencies data", "Test workflow by config"):
            command = next(step for step in steps if step["name"] == name)["with"]["command"]
            self.assertIn('cd "$RUNNER_TEMP"', command)
            self.assertLess(command.index('cd "$RUNNER_TEMP"'), command.index("python"))
        command = next(step for step in steps if step["name"] == "Test workflow by config")["with"]["command"]
        self.assertIn('"$GITHUB_WORKSPACE/examples/benchmarks/LightGBM/', command)
        self.assertIn("not in pathlib.Path(qlib.__file__).resolve().parents", command)

    def test_consistency_and_native_import_are_checked(self):
        for name, workflow in self.workflows.items():
            with self.subTest(workflow=name):
                steps = workflow["jobs"]["build"]["steps"]
                self.assertTrue(any(step.get("run") == "python -m pip check" for step in steps))
                native = next(step for step in steps if step["name"] == "Verify native solvers on Windows Python 3.8")
                self.assertIn("matrix.python-version == '3.8'", native["if"])
                self.assertIn("matrix.os == 'windows-latest'", native["if"])
                self.assertIn("import cvxpy, osqp", native["run"])
                self.assertEqual(steps[-1]["name"], "Report installed dependencies")
                self.assertEqual(steps[-1]["if"], "always()")

    def test_dependabot_action_updates_use_ci_commit_prefix(self):
        config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
        updates = [entry for entry in config["updates"] if entry["package-ecosystem"] == "github-actions"]
        self.assertTrue(updates)
        for entry in updates:
            with self.subTest(directory=entry["directory"]):
                self.assertEqual(entry["commit-message"], {"prefix": "ci", "include": "scope"})

    def test_remote_actions_use_full_commit_shas(self):
        paths = sorted((ROOT / ".github/workflows").glob("*.yml"))
        paths += sorted((ROOT / ".github/workflows").glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            for job in workflow["jobs"].values():
                for entry in [job] + job.get("steps", []):
                    reference = entry.get("uses", "")
                    if not reference or reference.startswith("./"):
                        continue
                    with self.subTest(workflow=path.name, action=reference):
                        self.assertRegex(reference, r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")

    def test_title_lint_uses_a_lockfile_and_no_dynamic_download(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/lint_title.yml").read_text(encoding="utf-8"))
        steps = workflow["jobs"]["lint-title"]["steps"]
        setup = next(step for step in steps if step["name"] == "Setup Node.js")
        self.assertEqual(setup["with"]["node-version"], "22")
        install = next(step for step in steps if step["name"] == "Install commitlint")
        self.assertIn("npm ci", install["run"])
        validate = next(step for step in steps if step["name"] == "Validate PR Title with commitlint")
        self.assertIn("npx --no-install", validate["run"])
        self.assertEqual(validate["env"]["BODY"], "${{ github.event.pull_request.title }}")
        self.assertNotIn("${{", validate["run"])
        manifest = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
        lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["devDependencies"], lock["packages"][""]["devDependencies"])
        for name, version in manifest["devDependencies"].items():
            self.assertEqual(version, lock["packages"]["node_modules/" + name]["version"])

    def test_workflow_defaults_mlflow_allow_file_store(self):
        for rel_path in (
            "qlib/workflow/__init__.py",
            "qlib/workflow/expm.py",
            "qlib/workflow/exp.py",
            "qlib/workflow/recorder.py",
        ):
            with self.subTest(module=rel_path):
                tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
                calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setdefault"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "environ"
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == "os"
                    and len(node.args) == 2
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[1], ast.Constant)
                    and (node.args[0].value, node.args[1].value) == ("MLFLOW_ALLOW_FILE_STORE", "true")
                ]
                self.assertTrue(calls)


if __name__ == "__main__":
    unittest.main()
