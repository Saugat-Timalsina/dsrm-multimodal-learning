"""Read-only release and optional custodian checks. No scientific pipeline imports."""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'eeg_ecg_study/results'
MODELS = ('SVM', 'Random Forest', 'kNN')
MODES = ('EEG', 'ECG', 'EEG+ECG')
METRICS = ('balanced_accuracy', 'macro_f1')
SIZES = {'2': (25, 250), '3': (18, 214)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    check(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12), f'{a} differs from {b}')


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def one(base, pattern):
    p, = base.glob(pattern)
    return p


def keyed(records, fields):
    result = {}
    for r in records:
        k = tuple(r[x] for x in fields.split())
        check(k not in result, f'duplicate {fields}')
        result[k] = r
    return result


def integrity():
    manifest = rows(ROOT / 'RELEASE_MANIFEST.csv')
    for r in manifest:
        p = ROOT / r['release_path']
        check(p.resolve().is_relative_to(ROOT) and not p.is_symlink(), 'unsafe path')
        check(p.stat().st_size == int(r['bytes']) and digest(p) == r['sha256'], p)
    for folder in ('primary', 'secondary_pooled', 'presentation'):
        base = RESULTS / folder
        freeze = json.loads(one(base, '*freeze.json').read_text())
        for p in base.iterdir():
            if p.suffix in ('.csv', '.pdf', '.png'):
                check(digest(p) == freeze['output_hashes'][p.name], p)
    print(f'PASS {len(manifest)} release hashes and distributed reporting outputs')


def reporting():
    base = RESULTS / 'primary'
    support = RESULTS / 'support'
    perf = keyed(rows(one(support, '*performance_summary.csv')), 'experiment model modality')
    contrasts = keyed(rows(one(support, '*contrasts.csv')), 'experiment model metric contrast')
    check((len(perf), len(contrasts)) == (18, 24), 'support coverage')
    for e, (n, size) in SIZES.items():
        a, = rows(one(base, f'*A_exp{e}_*.csv'))
        fields = 'participant_n row_count attend_rows distract_rows eeg_feature_count ecg_feature_count fusion_feature_count'
        check([int(a[x]) for x in fields.split()] == [n, size, size//2, size//2, 12, 3, 15], 'cohort')
        b = keyed(rows(one(base, f'*B_exp{e}_*.csv')), 'experiment model modality')
        c = keyed(rows(one(base, f'*C_exp{e}_*.csv')), 'experiment model metric contrast')
        check(set(b) == set(itertools.product([e], MODELS, MODES)), 'performance coverage')
        expected = itertools.product([e], MODELS, METRICS, ['EEG+ECG_minus_EEG', 'EEG+ECG_minus_ECG'])
        check(set(c) == set(expected), 'contrast coverage')
        for data, original in [(b, perf), (c, contrasts)]:
            for k, r in data.items():
                check(int(r['n_participants']) == n, 'participant count')
                for field, value in r.items():
                    if original[k][field] != value:
                        close(original[k][field], value)
        adjusted = 0
        for i, (k, r) in enumerate(sorted(c.items(), key=lambda t: float(t[1]['wilcoxon_p_unadjusted']))):
            adjusted = min(1, max(adjusted, (len(c)-i)*float(r['wilcoxon_p_unadjusted'])))
            close(adjusted, r['wilcoxon_p_holm'])
            check(adjusted >= .05 and r['holm_reject_0_05'] == 'False', 'Holm decision')
            _, m, metric, contrast = k
            field = 'mean_' + metric
            difference = float(b[e, m, MODES[2]][field]) - float(b[e, m, contrast.split('_minus_')[1]][field])
            close(difference, r['mean_paired_difference'])
        print(f'E{e} | {n} participants | {size} trials | 0/12 Holm rejections')
        for m in MODELS:
            print(m, 'mean balanced accuracy (EEG, cardiac, fusion)',
                  *(round(float(b[e, m, v]['mean_balanced_accuracy']), 4) for v in MODES))
    return perf


def private_check(root, perf):
    for r in rows(ROOT / 'reproducibility/manifests/source_controls.csv'):
        check(digest(root / r['source']) == r['sha256'], r['source'])
    out = root / 'Phase6_ML/outputs'
    inputs = root / 'Phase6_ML/inputs/frozen'
    fields = 'experiment participant_id session condition trial'
    trials = {}
    columns = [f'eeg_{band}_{region}_log10_power' for band in ('theta','alpha','beta')
               for region in ('frontal','central','parietal','occipital')] + ['mean_hr','rmssd','sdnn']
    for e, (n, size) in SIZES.items():
        data = rows(inputs / f'exp{e}_features_v2.csv')
        check(len(data) == size and len({r['participant_id'] for r in data}) == n, 'V2 size')
        check(Counter(r['condition'] for r in data) == dict(Attend=size//2, Distract=size//2), 'balance')
        for r in data:
            check(r['experiment'] == e and r['feature_qc_status'] == 'PASS', 'V2 QC')
            close(float(r['window_end_s']) - float(r['window_start_s']), 120)
            check(list(r)[9:] == columns and all(math.isfinite(float(r[x])) for x in columns), 'features')
        trials.update(keyed(data, fields))
    phase5 = root / 'bbbd_phase5'
    old = {}
    qc = {}
    for e in SIZES:
        old.update(keyed(rows(phase5 / f'outputs/features/exp{e}_features.csv'), fields))
        qc.update(keyed(rows(phase5 / f'outputs/qc_v2/exp{e}_feature_extraction_v2_qc.csv'), fields))
    removed = keyed(rows(phase5 / 'outputs/qc_v2/phase5_v2_exclusions.csv'), fields)
    check(len(old) == 466 and len(removed) == 2 and set(old)-set(removed) == set(trials), 'paired removal')
    check(qc.keys() == trials.keys(), 'V2 QC keys')
    for k, r in trials.items():
        for field in ['window_start_s', 'window_end_s', 'mean_hr', 'rmssd', 'sdnn']:
            close(r[field], old[k][field])
        check(qc[k]['status'] == 'PASS' and int(qc[k]['n_channels']) == 64
              and float(qc[k]['sfreq_hz']) == 128 and int(qc[k]['n_window_samples']) == 15360, 'EEG QC')
    rr = rows(phase5 / 'outputs/qc/rr_qc_all_trials.csv')
    check(len(rr) == 466 and all(r['rr_qc_status'] == 'PASS' for r in rr), 'RR QC')
    builder = ast.parse(one(phase5, 'scripts/14_*.py').read_text())
    regions, = [ast.literal_eval(n.value) for n in builder.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'REGIONS']
    check(regions == json.loads((phase5/'config/eeg_channel_region_mapping.json').read_text())['regions'],
          'regional mapping')
    grid = json.loads(one(RESULTS/'support', '*grid_order.json').read_text())
    for stage, model in zip('def', MODELS):
        run = json.loads(one(RESULTS/'support', f'phase6{stage}_*manifest.json').read_text())
        check(run['model']['grid'] == grid[model], 'model grid')
        check(run['modalities'] == dict(zip(MODES, [columns[:12], columns[12:], columns])), 'model features')
        scaling = run['model']['standardization']
        check((scaling is False if stage == 'e' else 'StandardScaler' in scaling), 'scaling')
    print('PASS V1 carry-forward, V2 QC, regional map, model grids and scaling records')
    folds = keyed(rows(one(out,'6B*/*assignments.csv')),fields)
    check(folds.keys() == trials.keys(), 'outer coverage')
    inner = rows(one(out,'6C*/*inner_fold_audit.csv'))
    pairs = keyed(inner,'experiment outer_test_participant inner_validation_participant')
    expected = {(e,x,y) for e in SIZES for x,y in itertools.permutations({k[1] for k in trials if k[0]==e},2)}
    check(set(pairs) == expected and all(r['structure_pass']=='True' for r in inner),'inner audit')
    saved = keyed(rows(one(out,'6G*/*participant_metrics.csv')), 'experiment model modality participant_id')
    scores = defaultdict(list)
    counts = Counter()
    for stage, model in zip('DEF', MODELS):
        pred = rows(one(out, f'6{stage}*/*outer_predictions.csv'))
        indexed = keyed(pred, fields+' modality')
        check(set(indexed) == {k+(m,) for k in trials for m in MODES}, 'prediction keys')
        for key, r in indexed.items():
            e, person = key[:2]
            fold = folds[key[:-1]]
            check(person == r['outer_test_participant'] == fold['held_out_participant']
                  and fold['outer_fold_id'] == r['outer_fold_id'], 'held-out mismatch')
            check(r['predicted_label'] in ('Attend','Distract'), 'label')
            counts[e] += 1
            scores[e,model,key[-1],person].append((r['condition'], r['predicted_label']))
    check(set(scores)==set(saved) and counts=={'2':2250,'3':1926}, 'prediction coverage')
    means = defaultdict(list)
    for k, labels in scores.items():
        matrix = Counter(labels)
        a,b,c,d = [matrix[x] for x in itertools.product(('Attend','Distract'),repeat=2)]
        values = ((a/(a+b)+d/(c+d))/2, (2*a/(2*a+b+c)+2*d/(2*d+b+c))/2)
        for metric, value in zip(METRICS, values):
            close(value,saved[k][metric])
            means[k[:3],metric].append(value)
    for (k,metric), values in means.items():
        close(statistics.mean(values),perf[k]['mean_'+metric])
    print(f'PASS {sum(counts.values())} held-out rows {dict(counts)}, {len(scores)} participant score pairs, {len(inner)} recorded inner folds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='optional authorized original project root')
    args = parser.parse_args()
    integrity()
    performance = reporting()
    if args.source:
        private_check(args.source, performance)
