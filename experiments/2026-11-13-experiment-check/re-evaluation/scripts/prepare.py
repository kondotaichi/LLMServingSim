#!/usr/bin/env python3
"""Snapshot the fixed-RAN inputs without running simulations."""
import json
import shutil
from pathlib import Path
from prepare_replicates import build

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
SOURCE = REPO / 'experiments/2026-08-25-storyline'

def main():
    target = ROOT / 'inputs'
    if target.exists():
        raise SystemExit('inputs already exists; archive it before preparing again')
    (target / 'configs').mkdir(parents=True)
    config = json.loads((SOURCE / '03_geographical_offload_merit/configs/airan_hongo_imbalanced_active20_pp1.json').read_text())
    for i, node in enumerate(config['nodes']):
        node['site'] = 'tokyo' if i < 4 else 'kagoshima'
        instance = node['instances'][0]
        instance.update(num_npus=1, tp_size=1, pp_size=1)
        instance['npu_mem']['mem_size'] = 23.89425
    (target / 'configs/pp1.json').write_text(json.dumps(config, indent=2) + '\n')
    pp2 = json.loads(json.dumps(config))
    pp2['nodes'] = pp2['nodes'][::2]
    pp2['num_nodes'] = len(pp2['nodes'])
    for node in pp2['nodes']:
        node['instances'][0].update(num_npus=2, pp_size=2)
    (target / 'configs/pp2.json').write_text(json.dumps(pp2, indent=2) + '\n')
    rows = [json.loads(line) for line in (SOURCE / '03_geographical_offload_merit/workloads_ai_70_30/hongo_peak_6x_repeat600_seed1_ai70_30.jsonl').read_text().splitlines()]
    assert len(rows) == 600
    output = target / 'workloads/seed1'
    output.mkdir(parents=True)
    (output / 'pp1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for row in rows:
        home, second = int(row['assigned_instance_id']), int(row['second_nearest_gpu_id'])
        row.update(physical_assigned_instance_id=home, physical_second_nearest_gpu_id=second,
                   pp_group_id=home // 2, pp_stage_id=home % 2,
                   assigned_instance_id=home // 2, second_nearest_gpu_id=second // 2)
    (output / 'pp2.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for seed in (2, 3):
        build(seed)
    placement = REPO / 'experiments/2026-08-21-local-hongo-workload-gh200-test/placements'
    (target / 'placements').mkdir()
    for name in ('hongo_users_8gpu.csv', 'hongo_gh200_gpus.csv'):
        shutil.copy2(placement / name, target / 'placements' / name)

if __name__ == '__main__':
    main()
