"""Compare final checkpoint evaluations against a manual baseline on identical episode seeds.
Reads only existing stage 06 data. No fabricated results or statistical claims.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from magswarm.evaluation import ROOT, write_csv

OUT = ROOT / 'stages/06_evaluacion/output'


def load(label):
    path = OUT / label
    meta = json.loads((path / 'metadata.json').read_text())
    with (path / 'episodes.csv').open() as f:
        rows = {int(r['seed']): r for r in csv.DictReader(f)}
    if set(rows) != set(meta['seeds']):
        raise ValueError(f'Missing episodes: {label}')
    return meta, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True)
    p.add_argument('--models', nargs='+', required=True, help='Final evaluation labels (one per training seed)')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    base_meta, base = load(args.baseline)
    if base_meta['model'] is not None:
        p.error('Baseline label must refer to a manual controller')
    out = []
    for label in [args.baseline, *args.models]:
        meta, rows = load(label)
        if (meta['task'], meta['n_particles'], set(rows)) != (base_meta['task'], base_meta['n_particles'], set(base)):
            p.error(f'Incompatible evaluation: {label}')
        # Same environment parameters except reward variant (which is why returns are not compared).
        def signature(m):
            kw = dict(m['env_overrides']); kw.pop('n_particles', None)
            tk = dict(kw.pop('task_kwargs', {})); tk.pop('sparse', None)
            return kw, tk, (m['config'] or {}).get('physics', {})
        if signature(meta) != signature(base_meta):
            p.error(f'Nonmatching environment parameters: {label}')
        success = np.array([int(rows[s]['exito']) for s in sorted(rows)])
        b = np.array([int(base[s]['exito']) for s in sorted(rows)])
        row = {'label': label, 'episodios': len(rows), 'exito_pct': 100*float(success.mean()),
               'delta_vs_baseline_pp': 100*float((success-b).mean()),
               'solo_rl_exito': int(((success == 1) & (b == 0)).sum()),
               'solo_baseline_exito': int(((success == 0) & (b == 1)).sum())}
        if meta['task'] == 'gather':
            row['fraccion_dentro_media'] = float(np.mean([float(r['fraction_inside']) for r in rows.values()]))
            row['todos_dentro_final_pct'] = 100*float(np.mean([int(r['todos_dentro_final']) for r in rows.values()]))
        else:
            row['distancia_final_media_mm'] = float(np.mean([float(r['distance']) for r in rows.values()]))
        out.append(row)
    write_csv(args.output, out)
    print(f'Comparison: {args.output}. Use rliable on the independent training seeds for IQM/CI.')


if __name__ == '__main__':
    main()
