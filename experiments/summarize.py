"""Export recorded metrics and learning curves; never evaluate or train a model."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/clash-synergy-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

METRICS = ('accuracy', 'roc_auc', 'log_loss', 'brier_score')


def summarize(paths, output, split='validation', title='Recorded experiments'):
    rows, curves = [], []
    for root in paths:
        for path in sorted(root.rglob('metrics.json')):
            report = json.loads(path.read_text())
            if split not in report:
                continue
            mode = report.get('attention_mode', 'independent' if 'architecture' in report else 'xgboost')
            seed = report.get('training_settings', {}).get('seed', report.get('parameters', {}).get('random_state'))
            label = f"{mode}/{report['feature_mode']}/{path.parent}"
            row = {'experiment': str(path.parent), 'model': mode, 'feature_mode': report['feature_mode'],
                   'seed': seed, 'split': split, **{k: report[split][k] for k in METRICS},
                   'trainable_parameters': report.get('parameter_count'),
                   'side_swap': report.get('side_swap', False),
                   'input_sha256': report.get('input_sha256'),
                   'stopped_by': report.get('stopped_by', 'not_recorded')}
            rows.append(row)
            curve_path = path.parent / 'learning_curve.json'
            if not curve_path.exists(): continue
            curve = json.loads(curve_path.read_text())
            if isinstance(curve, list):
                for point in curve:
                    curves.append({'experiment': label, 'step': point['epoch'],
                        'training_bce': point['train_loss'], 'validation_bce': point['validation_loss']})
            else:
                for i, value in enumerate(curve.get('validation_0', {}).get('logloss', []), 1):
                    curves.append({'experiment': label, 'step': i, 'training_bce': None, 'validation_bce': value})
    if not rows: raise ValueError(f'No recorded {split} metrics found.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'provenance.json').write_text(json.dumps({'title': title, 'split': split, 'sources': [str(p.resolve()) for p in paths]}, indent=2) + '\n')
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'learning_curves.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(2, 2, figsize=(12, max(7, len(rows) * .5)))
    labels = [f"{r['model']} | {r['feature_mode']} | {i+1}" for i, r in enumerate(rows)]
    for axis, metric in zip(axes.flat, METRICS):
        axis.barh(labels, frame[metric], color='#357ca5')
        axis.set_title(f"{split}: {metric}")
        axis.tick_params(axis='y', labelsize=9)
        axis.set_xlim(0, 1 if metric != 'log_loss' else max(1, frame[metric].max() * 1.1))
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(output / 'comparison.png', dpi=180); plt.close(fig)
    if curves:
        fig, axis = plt.subplots(figsize=(11, 6))
        for experiment, points in pd.DataFrame(curves).groupby('experiment', sort=False):
            short = str(Path(experiment).name)
            axis.plot(points['step'], points['validation_bce'], label=experiment.split('/')[0] + '/' + short)
            if points['training_bce'].notna().any():
                axis.plot(points['step'], points['training_bce'], linestyle='--', alpha=.5)
        axis.set(xlabel='Epoch / boosting round (model-specific)', ylabel='BCE', title=title + ': validation (solid) and training (dashed)')
        axis.legend(fontsize=7); fig.tight_layout(); fig.savefig(output / 'learning_curves.png', dpi=180); plt.close(fig)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--title', default='Recorded experiments')
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    summarize(args.paths, args.output_dir, args.split, args.title)


if __name__ == '__main__':
    main()
