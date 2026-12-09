#!/usr/bin/env python3
"""Compare same-button actions across causal environments, aligned to contact."""

import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from audit_sim_cross_environment_actions import ROOT, DATASETS, action_array, compare, write_json


OUTPUT = ROOT / "results/action_consistency_analysis/sim_main_seven_tasks_20261117/light_by_button"
METADATA = ROOT / "data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl"
BASE = DATASETS / "robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot"


def stats(rows, offset):
    reference = rows[0]
    selected = [row for row in rows[1:] if row["environment"] != reference["environment"]]
    prefix = "event" if offset == 0 else "aligned" if offset == 11 else "core"
    outcomes = [compare(reference[prefix], row[prefix]) for row in selected]
    values = [row["max_abs_difference"] for row in outcomes]
    return {"comparisons": len(outcomes), "exact": sum(row["exact"] for row in outcomes),
            "close_1e6": sum(row["prefix_close_1e6"] for row in outcomes),
            "max_abs_difference": max(values) if values else None,
            "median_max_abs_difference": float(np.median(values)) if values else None}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use a compute node")
    events = {}
    with METADATA.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["action"], row["physical_press_frame"], row["button_color"])
            events.setdefault(key, row)
    paths = list(dict.fromkeys(str(BASE / row["action"]) for row in events.values()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        arrays = dict(zip(paths, pool.map(action_array, paths)))
    rows = []
    episodes = collections.defaultdict(list)
    for row in events.values():
        episodes[row["action"]].append(row)
    for episode in episodes.values():
        previous = "initial"
        for row in sorted(episode, key=lambda item: item["physical_press_frame"]):
            action = arrays[str(BASE / row["action"])]; event = int(row["physical_press_frame"])
            if event < 11 or event + 11 > len(action):
                continue
            rows.append({"button": row["button_color"],
                         "environment": (bool(row["red_controls_lamp"]), bool(row["blue_controls_lamp"])),
                         "episode": row["episode_index"], "press_number": row["press_number"],
                         "previous_button": previous, "aligned": action[event-11:event+11],
                         "core": action[event-3:event+4], "event": action[event:event+1],
                         "path": row["action"], "frame": event})
            previous = row["button_color"]
    results = []
    for color in sorted(set(row["button"] for row in rows)):
        group = [row for row in rows if row["button"] == color]
        exact_strata = collections.defaultdict(list)
        for row in group:
            exact_strata[(row["press_number"], row["previous_button"])].append(row)
        matched = []
        for items in exact_strata.values():
            reference = items[0]
            for row in items[1:]:
                if row["environment"] != reference["environment"]:
                    matched.append(compare(reference["aligned"], row["aligned"]))
        command = np.concatenate([row["event"] for row in group], axis=0)
        result = {"button": color, "environment_count": len(set(row["environment"] for row in group)),
                  "press_count": len(group), "contact_aligned_22frames": stats(group, 11),
                  "contact_core_7frames": stats(group, 3), "contact_command": stats(group, 0),
                  "matched_press_number_and_previous_button": {
                      "comparisons": len(matched), "exact": sum(row["exact"] for row in matched),
                      "close_1e6": sum(row["prefix_close_1e6"] for row in matched),
                      "max_abs_difference": max((row["max_abs_difference"] for row in matched), default=None)},
                  "contact_command_min": command.min(axis=0).tolist(),
                  "contact_command_max": command.max(axis=0).tolist(),
                  "contact_command_mean": command.mean(axis=0).tolist()}
        environment_commands = {}
        for environment in sorted(set(row["environment"] for row in group)):
            values = np.concatenate([row["event"] for row in group if row["environment"] == environment], axis=0)
            environment_commands[str(environment)] = {"mean": values.mean(axis=0).tolist(),
                                                      "std": values.std(axis=0).tolist()}
        result["commands_by_environment"] = environment_commands
        results.append(result)
        print('[button-action]', json.dumps({k:v for k,v in result.items() if k != 'commands_by_environment'}), flush=True)
    write_json(OUTPUT / "summary.json", {"alignment": "physical_press_frame", "relative_frames": [-11, 10],
               "core_relative_frames": [-3, 3], "action_columns": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
               "results": results})
    lines = ['# Same-button action consistency across environments', '',
             'Actions are grouped by the button actually pressed and aligned to physical contact; action_id and clip-start jitter are not used for alignment.', '',
             '| Button | Aligned comparisons | Exact | Within 1e-6 | Maximum difference | Contact-only exact | Contact-only within 1e-6 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in results:
        a, b = row['contact_aligned_22frames'], row['contact_command']
        lines.append(f"| {row['button']} | {a['comparisons']} | {a['exact']} | {a['close_1e6']} | {a['max_abs_difference']:.8g} | {b['exact']} | {b['close_1e6']} |")
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
