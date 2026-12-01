"""Reproducibly subsample existing chronological splits for pipeline checks only."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def sample(source, output, train_rows=4096, validation_rows=1024, seed=42):
    rng = random.Random(seed)
    limits = {'train': train_rows, 'validation': validation_rows}
    if min(limits.values()) < 1: raise ValueError('Sample sizes must be positive.')
    rows = {key: [] for key in limits}; counts = {key: 0 for key in limits}
    vocabulary = set(); digest = hashlib.sha256()
    with source.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.strip(): continue
            row = json.loads(line); split = row['split']
            if split not in limits: continue
            if split == 'train':
                vocabulary.update(c['id'] for side in ('p1', 'p2') for c in row[side]['cards'])
            counts[split] += 1
            if len(rows[split]) < limits[split]: rows[split].append(row)
            else:
                index = rng.randrange(counts[split])
                if index < limits[split]: rows[split][index] = row
    sampled = {c['id'] for row in rows['train'] for side in ('p1', 'p2') for c in row[side]['cards']}
    if sampled != vocabulary:
        raise ValueError('Sample omitted training cards; increase --train-rows to retain the full pool.')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'matches.jsonl').open('w') as stream:
        for split in limits:
            for row in sorted(rows[split], key=lambda r: (r['battle_time'], r['match_id'])):
                stream.write(json.dumps(row) + '\n')
    manifest = {'parent_input_sha256': digest.hexdigest(), 'seed': seed,
                'sample_counts': {key: len(value) for key, value in rows.items()},
                'parent_counts': counts, 'training_cards': len(vocabulary),
                'purpose': 'Smoke test only; not full-data evidence.', 'test_evaluated': False}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/processed/combined/matches.jsonl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(sample(args.input, args.output_dir, args.train_rows, args.validation_rows, args.seed), indent=2))


if __name__ == '__main__':
    main()
