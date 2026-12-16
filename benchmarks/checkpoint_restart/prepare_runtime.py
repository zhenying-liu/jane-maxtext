# Copyright 2023–2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: disable=line-too-long, disable=bare-except, consider-using-generator
"""Apply the exact PR patch to the pinned image; archive source per rank."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

rank = os.environ["NODE_RANK"]
root = Path("/opt/maxtext")
source = root / "src/maxtext/utils/maxtext_utils.py"
archive = Path("/benchmark/runtime-source") / rank
archive.mkdir(parents=True, exist_ok=True)
baseline = archive / "baseline.py"
if not baseline.exists():
  if (
      hashlib.sha256(source.read_bytes()).hexdigest()
      != "57bfe99689a8898bb898630c55bc0d312a08f885f56c4220aa93daffb1f84f88"
  ):
    raise RuntimeError("Pinned-image MaxText source differs from reviewed baseline")
  shutil.copy2(source, baseline)
shutil.copy2(baseline, source)
if sys.argv[1] == "pr6640":
  subprocess.run(["patch", "--fuzz=0", "-p1", "-i", "/harness/pr6640.patch"], cwd=root, check=True)
shutil.copy2(source, archive / (sys.argv[1] + ".py"))
(archive / (sys.argv[1] + ".json")).write_text(
    json.dumps(
        {
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pr_commit": "e3c7e9e4f23e3f596dbc0e20df42446fb248192f" if sys.argv[1] == "pr6640" else None,
            "patch_sha256": hashlib.sha256(Path("/harness/pr6640.patch").read_bytes()).hexdigest(),
        },
        indent=2,
    )
    + "\n"
)
