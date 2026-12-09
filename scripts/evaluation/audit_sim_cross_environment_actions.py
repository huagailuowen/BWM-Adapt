#!/usr/bin/env python3
"""Compare same-level action arrays across physical environments; no video I/O."""

import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT.parents[1] / "datasets"
OUTPUT = ROOT / "results/action_consistency_analysis/sim_main_seven_tasks_20261117"
TASKS = {
    "event80": {
        "base": "pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine",
        "metadata": ["data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl"],
        "environment": ["friction_mu"], "window": [65, 106, 1]},
    "gravity": {
        "base": "gravity/change_gravity_lerobot_v21",
        "metadata": ["data/gravity_bwm_full61_20260710/train.jsonl"],
        "environment": ["gravity_mps2"], "window": [0, 61, 1]},
    "mass_collision": {
        "base": "mass/libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine",
        "metadata": ["data/mass_collision_noleak_all30_mainview_bwm_full61_20260828/train.jsonl"],
        "environment": ["target_mass_kg"], "window": [0, 61, 1]},
    "mass_balance": {
        "base": "mass_balance/libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine",
        "metadata": ["data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/train.jsonl"],
        "environment": ["mass_ratio"], "window": [0, 81, 2]},
    "light_switch": {
        "base": "robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot",
        "metadata": ["data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl"],
        "environment": ["red_controls_lamp", "blue_controls_lamp"], "window": None},
    "mass_friction": {
        "base": "mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine",
        "metadata": ["data/mass_friction_joint100_bwm_full61_20260718/train.jsonl",
                     "data/mass_friction_joint100_bwm_full61_20260718/train_active84_91267_step7172.jsonl"],
        "environment": ["target_mass_kg", "target_table_friction_mu"], "window": [0, 61, 1]},
    "pushbox_multibackground": {
        "base": "pushbox_various_env/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine",
        "metadata": ["data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl"],
        "environment": ["physical_friction_mu"], "window": [65, 106, 1]},
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def environment(row, keys):
    values = tuple(row.get(key) for key in keys)
    if all(value is None for value in values):
        for key in ("environment_group_id", "group_id", "ratio_index", "gravity_index", "friction_mu"):
            if row.get(key) is not None:
                return (row[key],)
        raise ValueError("No environment identifier in action metadata")
    return values


def action_path(row, base):
    value = row["action"]
    if isinstance(value, dict):
        value = value.get("path", value.get("file"))
    path = Path(value)
    return path if path.is_absolute() else base / path


def action_array(path):
    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    names = ["action"] if "action" in schema.names else [name for name in schema.names if name.startswith("action.")]
    if not names:
        raise ValueError(f"No action columns: {path}")
    table = file.read(columns=names, use_threads=False)
    arrays = []
    for name in names:
        value = np.asarray(table[name].to_pylist(), dtype=np.float64)
        arrays.append(value.reshape(len(value), -1))
    result = np.concatenate(arrays, axis=1)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite action array: {path}")
    return result


def compare(a, b):
    if a.shape[1] != b.shape[1]:
        return {"same_shape": False, "exact": False, "prefix_exact": False,
                "prefix_close_1e6": False, "max_abs_difference": None}
    length = min(len(a), len(b))
    delta = np.abs(a[:length] - b[:length])
    maximum = float(delta.max()) if delta.size else None
    return {"same_shape": a.shape == b.shape,
            "exact": a.shape == b.shape and np.array_equal(a, b),
            "prefix_exact": bool(delta.size and maximum == 0),
            "prefix_close_1e6": bool(delta.size and maximum <= 1e-6),
            "max_abs_difference": maximum,
            "channel_max_abs_difference": delta.max(axis=0).tolist() if delta.size else []}


def audit(task, config):
    metadata = next((ROOT / name for name in config["metadata"] if (ROOT / name).is_file()), None)
    if metadata is None:
        raise FileNotFoundError(f"No metadata for {task}")
    base = DATASETS / config["base"]
    episodes = {}
    nominal = collections.defaultdict(lambda: collections.defaultdict(set))
    first_keys = None
    with metadata.open() as stream:
        for line in stream:
            row = json.loads(line)
            if first_keys is None:
                first_keys = sorted(row)
            if "action" not in row:
                continue
            level = row.get("action_id", row.get("speed_index", row.get("support_bin_index")))
            if level is None:
                continue
            env = environment(row, config["environment"])
            path = action_path(row, base)
            key = (str(path), str(level), env)
            background = row.get("environment_id", row.get("background_id", row.get("environment_index")))
            episodes.setdefault(key, {"path": path, "level": str(level), "env": env,
                                      "background": background, "row": row})
            for name, value in row.items():
                if isinstance(value, (str, int, float, bool)) and re.search(
                        r"action_amplitude|initial_speed_mps|push_action_peak_x$|sampled_support_offset_m|button_color|pressed_button|target_button|press_color", name):
                    if isinstance(value, float):
                        value = round(value, 6)
                    nominal[str(level)][name].add(str(value))
    groups = collections.defaultdict(list)
    if not episodes:
        raise ValueError(f"No action paths found in metadata: {metadata}")
    for episode in episodes.values():
        groups[episode["level"]].append(episode)
    cache = {}
    paths = list(dict.fromkeys(str(record["path"]) for record in episodes.values()))
    print('[action-start]', task, 'files', len(paths), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (path, value) in enumerate(zip(paths, pool.map(action_array, paths)), 1):
            cache[path] = value
            if index % 200 == 0:
                print('[action-read]', task, index, '/', len(paths), flush=True)

    def array(record):
        key = str(record["path"])
        if key not in cache:
            cache[key] = action_array(record["path"])
        return cache[key]

    levels = []
    comparisons = []
    background_comparisons = []
    for level, records in sorted(groups.items(), key=lambda item: float(item[0]) if item[0].replace('.', '', 1).isdigit() else item[0]):
        outcomes = []
        strata = collections.defaultdict(list)
        for record in records:
            strata[record["background"] if task == "pushbox_multibackground" else None].append(record)
        pairs = [(items[0], record) for items in strata.values() for record in items[1:]
                 if record["env"] != items[0]["env"]]
        for reference, record in pairs:
            a = array(reference)
            b = array(record)
            full = compare(a, b)
            window = config["window"]
            fixed = compare(a[slice(*window)], b[slice(*window)]) if window else None
            outcome = {"level": level, "reference_environment": reference["env"],
                       "environment": record["env"], "reference_path": str(reference["path"]),
                       "path": str(record["path"]), "reference_length": len(a), "length": len(b),
                       "full": full, "fixed_window": fixed}
            comparisons.append(outcome)
            outcomes.append(outcome)
        if task == "pushbox_multibackground":
            same_physics = collections.defaultdict(list)
            for record in records:
                same_physics[record["env"]].append(record)
            for items in same_physics.values():
                reference = items[0]
                for record in items[1:]:
                    if record["background"] != reference["background"]:
                        background_comparisons.append({"level": level,
                            "environment": record["env"], "reference_background": reference["background"],
                            "background": record["background"], "full": compare(array(reference), array(record))})
        values = [outcome["full"]["max_abs_difference"] for outcome in outcomes if outcome["full"]["max_abs_difference"] is not None]
        levels.append({"level": level, "environments": len(set(record["env"] for record in records)),
                       "comparisons": len(outcomes),
                       "full_exact": sum(row["full"]["exact"] for row in outcomes),
                       "common_prefix_exact": sum(row["full"]["prefix_exact"] for row in outcomes),
                       "common_prefix_close_1e6": sum(row["full"]["prefix_close_1e6"] for row in outcomes),
                       "fixed_window_exact": sum(bool(row["fixed_window"] and row["fixed_window"]["exact"]) for row in outcomes),
                       "maximum_difference": max(values) if values else None,
                       "median_difference": float(np.median(values)) if values else None,
                       "nominal_parameters": {key: sorted(values) for key, values in nominal[level].items()}})
    nominal_varies = {row["level"]: {k: v for k, v in row["nominal_parameters"].items() if len(v) > 1}
                      for row in levels if any(len(values) > 1 for values in row["nominal_parameters"].values())}
    result = {"task": task, "dataset": str(base), "metadata": str(metadata), "metadata_keys": first_keys,
              "environment_keys": config["environment"], "environment_count": len(set(r["env"] for r in episodes.values())),
              "episode_count": len(set(str(r["path"]) for r in episodes.values())), "level_count": len(levels),
              "comparison_count": len(comparisons), "full_exact": sum(r["full"]["exact"] for r in comparisons),
              "common_prefix_exact": sum(r["full"]["prefix_exact"] for r in comparisons),
              "common_prefix_close_1e6": sum(r["full"]["prefix_close_1e6"] for r in comparisons),
              "fixed_window": config["window"],
              "fixed_window_exact": sum(bool(r["fixed_window"] and r["fixed_window"]["exact"]) for r in comparisons),
              "cross_background_comparisons": len(background_comparisons),
              "cross_background_full_exact": sum(row["full"]["exact"] for row in background_comparisons),
              "cross_background_prefix_close_1e6": sum(row["full"]["prefix_close_1e6"] for row in background_comparisons),
              "varying_nominal_parameters": nominal_varies, "levels": levels}
    write_json(OUTPUT / task / "summary.json", result)
    write_json(OUTPUT / task / "comparisons.json", comparisons)
    if background_comparisons:
        write_json(OUTPUT / task / "background_comparisons.json", background_comparisons)
    print('[action-audit]', json.dumps({k:v for k,v in result.items() if k not in ["levels", "metadata_keys", "varying_nominal_parameters"]}), flush=True)
    print('[action-levels]', task, json.dumps(levels[:2]), flush=True)
    return result


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use a compute node")
    summaries = []
    for task, config in TASKS.items():
        saved = OUTPUT / task / "summary.json"
        if saved.exists():
            previous = json.loads(saved.read_text())
            if previous["comparison_count"] > 0:
                summaries.append(previous)
                continue
        summaries.append(audit(task, config))
    write_json(OUTPUT / "summary.json", summaries)
    lines = ['# Cross-environment action consistency', '',
             'Same action level is compared across physical environments using stored action arrays, not rendered object motion. Exact means numerical equality; common-prefix equality separates array-length differences from changed commands. Fixed windows use half-open frame intervals.', '',
             '| Task | Environments | Levels | Comparisons | Full exact | Common prefix exact | Common prefix within 1e-6 | Fixed-window exact |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['task']} | {row['environment_count']} | {row['level_count']} | {row['comparison_count']} | {row['full_exact']} | {row['common_prefix_exact']} | {row['common_prefix_close_1e6']} | {row['fixed_window_exact']} |")
    lines += ['', 'Per-level nominal parameters, command differences, exact paths, and covered metadata are stored in the task subdirectories. Light action_id denotes press items; it is not assumed to be a globally aligned button category. Multi-background compares physical-friction environments over the saved formal support-candidate pool.', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
