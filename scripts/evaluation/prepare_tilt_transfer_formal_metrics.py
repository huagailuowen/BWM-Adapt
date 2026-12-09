#!/usr/bin/env python3
"""Expose completed tilt transfers to the frozen Event80 action evaluator."""
import argparse
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-root', type=Path, required=True)
    args = parser.parse_args()
    out = args.inference_root.resolve()
    protocol = out / 'protocol'
    source = json.loads((protocol / 'support_query_manifest.json').read_text())
    metadata = [json.loads(line) for line in (protocol / 'evaluation_metadata.jsonl').read_text().splitlines() if line.strip()]
    environments = []
    for environment in source['environments']:
        support = int(environment['support_indices'][0])
        environments.append(dict(
            environment_id=environment['environment_id'], mu_index=environment['group_id'],
            friction_mu=environment['equivalent_friction_mu'], domain='ood',
            tilt_domain=environment['domain'], support_indices=[support],
            query_indices=environment['query_indices']))
        for index in environment['query_indices']:
            row = metadata[index]
            name = f'sample{index:04d}_episode{int(row["episode_index"]):06d}_frames0065-0105.mp4'
            paths = {
                'initial_z': out / 'raw/initial_z' / name,
                'ttt': out / 'transfer/raw' / f'source{support:04d}_mu{row["friction_mu"]:.6f}' / name,
            }
            for method, prediction in paths.items():
                if not prediction.is_file():
                    raise FileNotFoundError(prediction)
                destination = out / 'formal_methods' / method / 'predictions' / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_symlink():
                    if destination.resolve() != prediction.resolve():
                        raise ValueError(f'Conflicting prediction link: {destination}')
                elif destination.exists():
                    raise ValueError(f'Refusing to replace existing file: {destination}')
                else:
                    destination.symlink_to(prediction)
    manifest = dict(
        evaluation_id=source['evaluation_id'] + '_formal_action_metrics',
        support_size=1, environments=environments,
        protocol='Legacy Event80 observed-support plus model-predicted query candidate outcomes; query GT is scoring-only.',
        note='All new gravity environments are marked OOD here; flat-versus-tilted breakdown remains in assessment/summary.json.')
    manifest_path = protocol / 'formal_action_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    config = yaml.safe_load((ROOT / 'configs/evaluation/event80/informative_support_complete_benchmark.yaml').read_text())
    config.update(benchmark_root=str(out), protocol_path=str(manifest_path),
                  metadata_path=str(protocol / 'evaluation_metadata.jsonl'),
                  dataset_root=source['dataset_root'], output_root=str(out / 'assessment/formal'),
                  methods={'initial_z': 'formal_methods/initial_z', 'ttt': 'formal_methods/ttt'},
                  use_model_predictions_for_support=False)
    path = protocol / 'formal_evaluation_config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'[formal metrics] config={path} environments={len(environments)} queries=135', flush=True)


if __name__ == '__main__':
    main()
