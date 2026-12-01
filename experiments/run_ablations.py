"""Print (default) or run the controlled 4 x 2 neural ablation matrix."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.train_independent_deck import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/processed/combined/matches.jsonl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--include-xgboost', action='store_true', help='Also retrain both tree baselines with a 5,000-round limit and validation early stopping.')
    parser.add_argument('--execute', action='store_true', help='Launch training; otherwise only print commands.')
    parser.add_argument('--side-swap', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    commands = []
    for seed in args.seeds:
        for mode in ('independent', 'self', 'cross', 'full'):
            for features in ('deck-only', 'with-player-stats'):
                command = [sys.executable, str(ROOT / 'models/train_independent_deck.py'),
                    '--input', str(args.input.resolve()), '--output-dir', str(args.output_dir / f'seed-{seed}' / mode),
                    '--attention', mode, '--features', features, '--seed', str(seed),
                    '--epochs', str(args.epochs), '--patience', str(args.patience),
                    '--threads', str(args.threads), '--batch-size', str(args.batch_size),
                    '--side-swap' if args.side_swap else '--no-side-swap']
                if mode == 'independent': command.append('--match-full-parameters')
                commands.append(command)
    if args.include_xgboost:
        baseline = args.input.parent / 'baseline.csv'
        if not baseline.is_file(): parser.error('--include-xgboost requires baseline.csv beside matches.jsonl.')
        for seed in args.seeds:
            for features in ('deck-only', 'with-player-stats'):
                commands.append([sys.executable, str(ROOT / 'models/train_xgboost.py'),
                    '--input', str(baseline.resolve()), '--output-dir', str(args.output_dir / f'seed-{seed}' / 'xgboost'),
                    '--features', features, '--seed', str(seed), '--threads', str(args.threads),
                    '--n-estimators', '5000', '--early-stopping-rounds', '100'])
    if args.execute:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error('Use a new, empty experiment directory to preserve previous runs.')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {'input': str(args.input.resolve()), 'input_sha256': digest(args.input),
                    'commands': commands, 'test_evaluated': False}
        for name in ('baseline.csv', 'quality_report.json'):
            path = args.input.parent / name
            if path.exists(): manifest[name + '_sha256'] = digest(path)
        (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for command in commands:
        print(shlex.join(command), flush=True)
        if args.execute:
            env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
            subprocess.run(command, check=True, cwd=ROOT, env=env)


if __name__ == '__main__':
    main()
