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
"""Validate MaxText benchmark events and produce two concise timing tables."""
import argparse
import json
from pathlib import Path


def read_events(path):
  """Read complete JSONL events, allowing a truncated final crash record."""
  if not path.exists():
    return []
  raw = path.read_text()
  lines = raw.splitlines()
  rows = []
  for i, line in enumerate(lines):
    try:
      rows.append(json.loads(line))
    except json.JSONDecodeError:
      if i == len(lines) - 1 and not raw.endswith("\n"):
        break
      raise
  return rows


def one(rows, name):
  """Require exactly one event at a required boundary."""
  matches = [r for r in rows if r["event"] == name]
  if len(matches) != 1:
    raise ValueError(f"Expected one {name}; found {len(matches)}")
  return matches[0]


def summarize_phase(spec, phase, base):
  """Validate every rank and derive additive timing windows."""
  root = Path(spec["directory"])
  if not root.is_absolute():
    root = base / root
  metadata_path = root / "experiment.json"
  meta = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
  ranks = []
  problems = []
  qualified = False
  for rank in range(spec["processes"]):
    try:
      rows = read_events(root / "events" / f"{phase['name']}.rank{rank}.jsonl")
      if any(r["rank"] != rank or r["phase"] != phase["name"] for r in rows):
        raise ValueError("Mismatched phase/rank identity")
      topology = [r for r in rows if r["event"] == "device_topology"]
      if topology:
        t = one(rows, "device_topology")
        if (t["global_devices"], t["processes"]) != (spec["devices"], spec["processes"]):
          raise ValueError("Wrong topology")
        if t["local_devices"] * spec["processes"] != spec["devices"]:
          raise ValueError("Unexpected local device count")
      elif not spec.get("allow_missing_topology", False):
        raise ValueError("Missing topology evidence")
      else:
        qualified = True
      restore = one(rows, "orbax_restore")
      if restore["step"] != spec["checkpoint_step"]:
        raise ValueError("Wrong checkpoint index")
      reads = [
          r
          for r in rows
          if r["event"] == "orbax_read_and_decode_shard" and r["start"] >= restore["start"] and r["end"] <= restore["end"]
      ]
      if not reads:
        raise ValueError("No shard-read timing")
      first = min(r["start"] for r in reads)
      last = max(r["end"] for r in reads)
      windows = [first - restore["start"], last - first, restore["end"] - last]
      if min(windows) < 0 or abs(sum(windows) - restore["seconds"]) > 1e-5:
        raise ValueError("Restore windows do not balance")
      result = {"rank": rank, "restore": restore["seconds"], "windows": windows}
      if phase["kind"] == "staged":
        one(rows, "staged_done")
        result["h2d"] = one(rows, "staged_host_to_gpu")["seconds"]
      else:
        one(rows, "maxtext_main_done")
        ready = one(rows, "training_step_ready")
        if ready["step"] != spec["resumed_step"]:
          raise ValueError("Wrong resumed update index")
        init = one(rows, "maxtext_initialize")
        setup = one(rows, "maxtext_training_setup")
        prep = one(rows, "maxtext_train_step_lower_compile_or_load")
        total = ready["elapsed_since_launch"]
        values = [
            total - (ready["end"] - init["start"]),
            setup["start"] - init["start"],
            restore["seconds"],
            setup["seconds"] - restore["seconds"],
            prep["seconds"],
            ready["seconds"],
            ready["end"] - setup["end"] - prep["seconds"] - ready["seconds"],
        ]
        if min(values) < -1e-5 or abs(sum(values) - total) > 1e-5:
          raise ValueError("Restart layout changed or accounting does not balance")
        cache = [
            r
            for r in rows
            if r["event"] == "jax_executable_cache_lookup"
            and r.get("key", "").startswith(spec.get("training_cache_key_prefix", "jit_train_step-"))
        ]
        wanted = {"Available": True, "Empty": False}.get(phase["cache"])
        if wanted is not None and (len(cache) != 1 or cache[0]["hit"] is not wanted):
          raise ValueError("Training executable cache state not verified")
        result.update(accounting=values, total=total)
      ranks.append(result)
    except (ValueError, KeyError) as error:
      problems.append(f"rank {rank}: {error}")
  passed = len(ranks) == spec["processes"] and not problems
  return dict(  # pylint: disable=use-dict-literal
      label=spec["label"],
      phase=phase["name"],
      kind=phase["kind"],
      cache=phase["cache"],
      passed=passed,
      qualified=qualified,
      problems=problems,
      ranks=ranks,
      status=(
          "PASS"
          if passed
          else ("FAILED / NOT MEASURED" if meta.get("benchmark_exit_code") else "INCOMPLETE / NOT MEASURED")
      ),
      failure_reason=spec.get("failure_reason"),
      restore_rank=max(ranks, key=lambda r: r["restore"]) if passed else None,
      restart_rank=max(ranks, key=lambda r: r["total"]) if passed and phase["kind"] == "restart" else None,
      h2d_max=max(r["h2d"] for r in ranks) if passed and phase["kind"] == "staged" else None,
  )


def render(results):
  """Render restore and restart tables with failure qualifications."""
  lines = [
      "# Restore and restart timing summary",
      "",
      "All durations are seconds. **Available/Empty name the JAX executable cache**, not the Lustre cache. "
      "Both use fresh Python processes. Available avoids recompiling matching executables; Empty includes that cost. "
      "Filesystem and CUDA cache states are uncontrolled unless separately recorded.",
      "",
      "## 1. Restore time breakdown",
      "",
      "| Test / cache or diagnostic | Before reads | Read/placement window | After reads | Restore-ready total | Separate H2D diagnostic |",
      "| --- | ---: | ---: | ---: | ---: | ---: |",
  ]

  def f(value):
    return "—" if value is None else f"{value:.3f}"

  for case in results:
    label = (
        case["label"]
        + " / "
        + ("CPU-target diagnostic" if case["kind"] == "staged" else "cache " + case["cache"].lower())
    )
    rank = case["restore_rank"]
    values = rank["windows"] + [rank["restore"], case["h2d_max"]] if rank else [None] * 5
    if not rank:
      label += " — " + case["status"]
    lines.append("| " + label + " | " + " | ".join(f(x) for x in values) + " |")
  lines += [
      "",
      "Native rows end at GPU readiness. CPU-target diagnostic rows end at pinned-host readiness; "
      "their final column is a separate synchronized H2D measurement, maximized independently across ranks. "
      "It is not part of native restore and must not be added to native totals. "
      "The central window includes overlapping reads, decode, host work and placement; it is not exclusive disk time.",
      "",
      "## 2. Full restart time breakdown",
      "",
      "| Test / executable cache | Launch/imports | Init/coordination | Restore | Other setup | Executable prep | First update | Other | Total |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for case in results:
    if case["kind"] != "restart":
      continue
    rank = case["restart_rank"]
    label = case["label"] + " / cache " + case["cache"].lower()
    values = rank["accounting"] + [rank["total"]] if rank else [None] * 8
    if not rank:
      label += " — " + case["status"]
    lines.append("| " + label + " | " + " | ".join(f(x) for x in values) + " |")
  lines += [
      "",
      "Each restore row uses its slowest restore rank; each restart row uses its slowest full-restart rank. "
      "These may differ, so their restore cells need not match. Restart cells are additive on that same rank "
      "(minor rounding differences remain). Restart starts before Python imports and ends at the first completed "
      "resumed update; scheduler/container startup is excluded. Missing or failed measurements are not zero.",
      "",
  ]
  notes = []
  for case in results:
    if case["failure_reason"] and case["failure_reason"] not in notes:
      notes.append(case["failure_reason"])
  for note in notes:
    lines.append("- " + note)
  if any(r["qualified"] for r in results):
    lines += [
        "",
        "Historical qualification: some runs lack a topology event; their expected topology comes from the explicit manifest, not inferred rank counts.",
    ]
  return "\n".join(lines) + "\n"


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  manifest = json.loads(args.manifest.read_text())
  results = [
      summarize_phase(spec, phase, args.manifest.resolve().parent)
      for spec in manifest["runs"]
      for phase in spec["phases"]
  ]
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(render(results))
  args.output.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
  print(args.output)
  print("Validated phases:", sum(r["passed"] for r in results), "/", len(results))


if __name__ == "__main__":
  main()
