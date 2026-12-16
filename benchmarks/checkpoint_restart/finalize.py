# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Retain phase exit evidence and summarize independently completed phases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
metadata = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
metadata.update(benchmark_exit_code=int(sys.argv[2]), terminal_epoch=time.time())
(root / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
runs = []
for arm in ["baseline", "pr6640"]:
  runs.append(
      dict(
          metadata,
          label=metadata["label"] + " / " + arm,
          phases=[phase for phase in metadata["phases"] if phase["name"].startswith(arm + "_")],
      )
  )
manifest = root / "manifest.json"
manifest.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
subprocess.run(
    [
        sys.executable,
        os.environ["HARNESS_DIR"] + "/summarize_runs.py",
        "--manifest",
        str(manifest),
        "--output",
        str(root / "results.md"),
    ],
    check=True,
)
