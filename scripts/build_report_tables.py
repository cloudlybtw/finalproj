"""Generate every report number and table row from the saved v2 results (no fitting).

Writes report/generated/numbers.tex (one \\newcommand per number) and *_rows.tex fragments, so the
report text contains no hand-typed results.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / 'results', ROOT / 'report/generated'


def pct(value, digits=3):
    return f'{100 * value:.{digits}f}'


def signed(value, digits=3):
    return f'{value:+.{digits}f}'.replace('-', '$-$').replace('+', '$+$')


def listing(values):
    return ', '.join(str(int(v)) for v in values)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'config.json').read_text())
    table = pd.read_csv(R / 'comparison.csv')
    summary = pd.read_csv(R / 'summary.csv').set_index('variant')
    pairs = pd.read_csv(R / 'matched_seed_deltas.csv')
    runs = pd.read_csv(R / 'training_runs.csv')
    diagnostics = pd.read_csv(R / 'training_diagnostics.csv').set_index('run')
    classes = pd.read_csv(R / 'class_metrics.csv')
    baseline = json.loads((R / 'baseline_tuning.json').read_text())
    audit = json.loads((R / 'data_audit.json').read_text())
    checks = json.loads((R / 'checks.json').read_text())
    boot = json.loads((R / 'bootstrap.json').read_text())
    verdict = json.loads((R / 'hypothesis_verdict.json').read_text())
    pilot = json.loads((R / 'pilot_comparison.json').read_text())
    errors = json.loads((R / 'errors.json').read_text())['examples']
    val_test = pd.read_csv(R / 'val_test_gap.csv')
    env = json.loads((R / 'environment.json').read_text())
    seeds = cfg['seeds']

    m = {}
    for variant, prefix in [('logistic', 'Log'), ('cnn', 'Plain'), ('dropout', 'Drop')]:
        for metric, suffix in [('accuracy', 'Acc'), ('macro_f1', 'Fone')]:
            m[prefix + suffix] = pct(summary.loc[variant, f'{metric}_mean'])
            if variant != 'logistic':
                m[prefix + suffix + 'SD'] = pct(summary.loc[variant, f'{metric}_sd'])
        m[prefix + 'Time'] = f"{summary.loc[variant, 'train_seconds_mean']:.1f}"
        if variant != 'logistic':
            m[prefix + 'TimeSD'] = f"{summary.loc[variant, 'train_seconds_sd']:.1f}"
            group = diagnostics[diagnostics.variant == variant]
            m[prefix + 'SelEpochs'] = listing(group.selected_epoch)
            m[prefix + 'MinLossEpochs'] = listing(group.min_val_loss_epoch)
            m[prefix + 'LossRise'] = f'{group.val_loss_rise.mean():.3f}'
            m[prefix + 'GapFinal'] = f'{group.gap_pp_final.mean():.2f}'
            m[prefix + 'GapSel'] = f'{group.gap_pp_selected.mean():.2f}'
            m[prefix + 'TrainFinal'] = pct(group.train_eval_macro_f1_final.mean(), 2)
            m[prefix + 'ValSel'] = pct(group.val_macro_f1_selected.mean(), 2)
    delta = pairs.delta_macro_f1_percentage_points
    low, high = boot['mean_delta_pp_interval']
    gain_low, gain_high = boot['cnn_minus_logistic_pp_interval']
    m.update({
        'LogC': f"{baseline['selected']['C']:g}", 'LogValFone': pct(baseline['selected']['macro_f1']),
        'LogIter': str(baseline['selected']['iterations']),
        'MeanDelta': signed(delta.mean()), 'MeanDeltaAbs': f'{abs(delta.mean()):.3f}',
        'DeltaLow': signed(low), 'DeltaHigh': signed(high),
        'FracPositive': f"{100 * boot['fraction_mean_delta_positive']:.0f}",
        'PositiveSeeds': str(int((delta > 0).sum())),
        'NeuralGain': f"{100 * (summary.loc['cnn', 'macro_f1_mean'] - summary.loc['logistic', 'macro_f1_mean']):.2f}",
        'GainLow': f'{gain_low:.2f}', 'GainHigh': f'{gain_high:.2f}',
        'SingleSE': f"{boot['single_accuracy_binomial_se_pp']:.2f}",
        'BootReps': f"{boot['replicates']:,}",
        'PilotPlainFone': pct(pilot['by_variant']['cnn']['pilot_macro_f1_mean']),
        'PilotDropFone': pct(pilot['by_variant']['dropout']['pilot_macro_f1_mean']),
        'PilotDelta': signed(pilot['pilot_mean_delta_pp']),
        'PilotPrefix': 'identical' if pilot['history_prefix_identical'] else 'not identical',
        'HTwoOutcome': verdict['H2_primary']['outcome'],
        'HOneAOutcome': verdict['H1a_plain_overfits']['outcome'],
        'HOneBOutcome': verdict['H1b_dropout_narrows_gap']['outcome'],
        'BaselineBudget': f"{baseline['total_seconds']:.1f}",
        'TotalCNNTime': f'{runs.train_seconds.sum():.0f}', 'MonitorTime': f'{runs.monitor_seconds.sum():.0f}',
        'NormMean': f"{audit['preprocessing']['mean']:.6f}", 'NormSD': f"{audit['preprocessing']['std']:.6f}",
        'CheckInitialLoss': f"{checks['finite_loss']:.3f}", 'CheckFinalLoss': f"{checks['subset_final_loss']:.5f}",
        'CNNParams': f"{checks['parameters']:,}", 'LogParams': f"{baseline['parameters']:,}",
        'ValTestMin': f'{val_test.val_minus_test_pp.min():.2f}', 'ValTestMax': f'{val_test.val_minus_test_pp.max():.2f}',
        'CPU': env.get('cpu_model', 'unknown CPU'), 'TorchVersion': env['versions']['torch'],
        'SklearnVersion': env['versions']['scikit-learn'], 'PythonVersion': env['python'].split()[0],
        'Epochs': str(cfg['epochs']), 'PilotEpochs': str(cfg['pilot_epochs']),
    })
    for i, seed in enumerate(seeds):
        m['McNemar' + 'ABC'[i]] = f"{pairs.mcnemar_exact_p[i]:.2f}"
        m['Delta' + 'ABC'[i]] = signed(delta[i], 2)
    rise = diagnostics.groupby('variant').val_loss_rise.mean()
    m['LossRiseCut'] = f"{100 * (1 - rise['dropout'] / rise['cnn']):.0f}"
    for variant, prefix in [('cnn', 'Plain'), ('dropout', 'Drop')]:
        group = diagnostics[diagnostics.variant == variant]
        m[prefix + 'ValFinal'] = pct(group.val_macro_f1_final.mean(), 2)
        old = pilot['by_variant'][variant]
        m[prefix + 'GainPilot'] = f"{100 * (old['v2_macro_f1_mean'] - old['pilot_macro_f1_mean']):.2f}"

    f1 = classes.groupby(['class_name', 'variant']).f1.mean()
    m.update({'ShirtLog': pct(f1['Shirt', 'logistic'], 2), 'ShirtPlain': pct(f1['Shirt', 'cnn'], 2),
              'ShirtDrop': pct(f1['Shirt', 'dropout'], 2)})
    confusion = pd.read_csv(R / f'confusion_dropout_{cfg["representative_seed"]}.csv', index_col=0)
    for name, (true, pred) in {'ShirtToTshirt': ('Shirt', 'T-shirt/top'), 'ShirtToCoat': ('Shirt', 'Coat'),
                               'ShirtToPullover': ('Shirt', 'Pullover'), 'TshirtToShirt': ('T-shirt/top', 'Shirt'),
                               'CoatToPullover': ('Coat', 'Pullover'), 'PulloverToCoat': ('Pullover', 'Coat'),
                               'CoatToShirt': ('Coat', 'Shirt'), 'PulloverToShirt': ('Pullover', 'Shirt')}.items():
        m[name] = str(int(confusion.loc[true, pred]))
    for variant, prefix in [('cnn', 'Plain'), ('dropout', 'Drop')]:
        counts = [pd.read_csv(R / f'confusion_{variant}_{s}.csv', index_col=0) for s in seeds]
        m[prefix + 'ShirtTshirtMean'] = f"{np.mean([c.loc['Shirt', 'T-shirt/top'] for c in counts]):.1f}"
        m[prefix + 'ShirtCoatMean'] = f"{np.mean([c.loc['Shirt', 'Coat'] for c in counts]):.1f}"
    for i, example in enumerate(errors[:4]):
        m['Err' + 'ABCD'[i]] = str(example['test_index'])

    # Post-hoc, validation-only checks (scripts/post_hoc_checks.py) and the pilot under the v2 rules.
    post = json.loads((R / 'post_hoc/summary.json').read_text())
    post_budget = pd.read_csv(R / 'post_hoc/budget_summary.csv')
    post_rates = pd.read_csv(R / 'post_hoc/learning_rate_runs.csv')
    post_paired = pd.read_csv(R / 'post_hoc/learning_rate_paired.csv')
    b, lr, old = post['budget'], post['learning_rate'], post['pilot']
    clear = [rate for rate, flag in lr['clear_dropout_effect'].items() if flag]
    m.update({
        'PHEpochs': str(b['epochs']), 'PHThreshold': f"{post['plan']['threshold_pp']:.2f}",
        'PHPrefix': 'exactly' if b['prefix_identical_all_runs'] else 'not exactly',
        'PHRuns': str(len(post_budget) + 2 * len(seeds) * 2),
        'PHClearRates': ', '.join(f'{float(r):g}' for r in clear) if clear else 'none',
        'PHMaxAbsDelta': f"{max(abs(v) for v in lr['mean_delta_pp'].values()):.2f}",
        'PilotSelPlain': listing(old['selected_epochs']['cnn']),
        'PilotSelDrop': listing(old['selected_epochs']['dropout']),
        'PilotFlagPlain': str(old['selected_in_last_3_epochs']['cnn']),
        'PilotFlagDrop': str(old['selected_in_last_3_epochs']['dropout']),
        'PilotDeltaLow': signed(old['mean_delta_pp_interval'][0], 2),
        'PilotDeltaHigh': signed(old['mean_delta_pp_interval'][1], 2),
        'PilotMcNemarMin': f"{min(old['mcnemar_exact_p'].values()):.2f}",
    })
    for variant, prefix in [('cnn', 'Plain'), ('dropout', 'Drop')]:
        group = post_budget[post_budget.variant == variant]
        m[prefix + 'SelFifty'] = listing(group.selected_epoch_50)
        m[prefix + 'AfterThirty'] = str(b['runs_selecting_after_30'][variant])
        m[prefix + 'MaxGain'] = f"{b['max_gain_pp'][variant]:.2f}"  # never negative: best of 50 >= best of 30
        m[prefix + 'GapFifty'] = f"{b['mean_gap_pp_50'][variant]:.2f}"
        m[prefix + 'Binding'] = 'binding' if b['binding'][variant] else 'not binding'
        m[prefix + 'BestRate'] = f"{lr['best_rate'][variant]:g}"
        m[prefix + 'RateShortfall'] = f"{lr['base_rate_shortfall_pp'][variant]:.2f}"
        m[prefix + 'RateAdequate'] = 'adequate' if lr['base_rate_adequate'][variant] else 'not adequate'
    tight = [v for v in ('cnn', 'dropout') if b['binding'][v]]
    m['BudgetVerdict'] = ('not binding for either variant' if not tight else 'binding for both variants'
                          if len(tight) == 2 else f"binding only for the {'plain CNN' if tight == ['cnn'] else 'dropout CNN'}")
    slow, base, fast = lr['rates']
    slow_runs = post_rates[post_rates.learning_rate == slow]
    fast_plain = post_rates[(post_rates.learning_rate == fast) & (post_rates.variant == 'cnn')]
    m.update({
        'LRSlowDelta': signed(lr['mean_delta_pp'][str(slow)], 2),
        'LRBaseDelta': signed(lr['mean_delta_pp'][str(base)], 2),
        'LRFastDelta': signed(lr['mean_delta_pp'][str(fast)], 2),
        'LRSlowSelMin': str(slow_runs.selected_epoch.min()), 'LRSlowSelMax': str(slow_runs.selected_epoch.max()),
        'LRFastMinLossPlain': listing(fast_plain.min_val_loss_epoch),
    })
    rows = []
    for rate in lr['rates']:
        part = post_rates[post_rates.learning_rate == rate]
        cells = []
        for variant in ('cnn', 'dropout'):
            values = part[part.variant == variant].val_macro_f1
            cell = f'{pct(values.mean(), 2)}\\,$\\pm$\\,{pct(values.std(ddof=1), 2)}'
            cells.append(f'\\textbf{{{cell}}}' if lr['best_rate'][variant] == rate else cell)
        deltas = post_paired[post_paired.learning_rate == rate].delta_pp
        label = f'{rate:g}' + ('$^{*}$' if rate == cfg['learning_rate'] else '')
        rows.append(f"{label} & {cells[0]} & {cells[1]} & {signed(deltas.mean(), 2)} & "
                    f"{int((deltas > 0).sum())}/{len(deltas)} \\\\")
    (OUT / 'lr_rows.tex').write_text('\n'.join(rows) + '\n')

    (OUT / 'numbers.tex').write_text('%% Generated by scripts/build_report_tables.py. Do not hand-edit.\n'
                                     + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in m.items()))

    candidates = baseline['candidates']
    best = baseline['selected']['C']
    cells = [(f"\\textbf{{{c['C']:g}}}" if c['C'] == best else f"{c['C']:g}",
              f"\\textbf{{{pct(c['macro_f1'], 2)}}}" if c['C'] == best else pct(c['macro_f1'], 2),
              str(c['iterations'])) for c in candidates]
    (OUT / 'baseline_rows.tex').write_text(
        '$C$ & ' + ' & '.join(c[0] for c in cells) + ' \\\\\n\\midrule\n'
        + 'Val.\\ F1 & ' + ' & '.join(c[1] for c in cells) + ' \\\\\n'
        + 'Iter. & ' + ' & '.join(c[2] for c in cells) + ' \\\\\n')

    rows = []
    for r in table.to_dict('records'):
        if r['variant'] == 'logistic':
            rows.append(f"Logistic ($C={best:g}$) & -- & -- & -- & -- & {pct(r['accuracy'])} & {pct(r['macro_f1'])} "
                        f"& {r['train_seconds']:.1f} \\\\")
            continue
        d = diagnostics.loc[r['run']]
        name = 'CNN' if r['variant'] == 'cnn' else 'CNN + dropout'
        rows.append(f"{name} & {int(r['seed'])} & {int(r['selected_epoch'])} & {int(d.min_val_loss_epoch)} & "
                    f"{d.gap_pp_final:.2f} & {pct(r['accuracy'])} & {pct(r['macro_f1'])} & {r['train_seconds']:.1f} \\\\")
    (OUT / 'run_rows.tex').write_text('\n'.join(rows) + '\n')

    rows = []
    for r in pairs.to_dict('records'):
        lo, hi = boot['per_seed_delta_pp_intervals'][str(int(r['seed']))]
        rows.append(f"{int(r['seed'])} & {pct(r['cnn_macro_f1'])} & {pct(r['dropout_macro_f1'])} & "
                    f"{signed(r['delta_macro_f1_percentage_points'])} & [{signed(lo, 2)}, {signed(hi, 2)}] & "
                    f"{r['mcnemar_exact_p']:.2f} \\\\")
    (OUT / 'paired_rows.tex').write_text('\n'.join(rows) + '\n')

    rows = []
    for label in range(10):
        group = classes[classes.class_id == label]
        values = group.groupby('variant').f1.mean()
        rows.append(f"{label} & {group.iloc[0].class_name} & {pct(values['logistic'], 2)} & "
                    f"{pct(values['cnn'], 2)} & {pct(values['dropout'], 2)} \\\\")
    (OUT / 'class_rows.tex').write_text('\n'.join(rows) + '\n')
    print('Generated', len(m), 'numbers and', len(list(OUT.glob('*_rows.tex'))), 'table fragments.')


if __name__ == '__main__':
    main()
