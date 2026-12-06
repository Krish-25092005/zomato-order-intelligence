"""Final ETA reporting, after training-only model selection has been locked.
Run from repository root: python scripts/partB_eta_finalize.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from scripts.partB_eta import COLUMNS, LOG, REPORT, TARGET, TRAIN, context, pipeline, sha, table
from src.features import RAW_INPUTS, build_features

TEST = Path('data/test.csv')
MODEL = Path('models/eta_pipeline.joblib')
MARK = '\n## 8. Final held-out evaluation'
TEST_COLS = ['test_rmse', 'test_mae', 'test_r2']


def segment_row(label, frame):
    if frame.empty:
        return (label, 0, 'N/A', 'N/A')
    r = frame['residual'].to_numpy()
    return (label, len(r), float(np.sqrt(np.mean(r**2))),
            float(np.std(r, ddof=1)) if len(r) > 1 else 'N/A')


def finalize():
    # Read training and selection records BEFORE opening the held-out set.
    train, counts, fit, val = context()
    log = pd.read_csv(LOG, dtype={'run_id': str, 'data_version': str})
    assert list(log.columns) == COLUMNS, 'Unexpected experiment log schema'
    assert log.run_id.is_unique, 'Duplicate run IDs'
    runs = log.loc[log.run_id.ne('FINAL')].copy()
    assert len(runs) == 78, 'Run the training stage first'
    assert runs[TEST_COLS].isna().all().all()
    assert np.isfinite(runs[['cv_rmse_mean', 'cv_rmse_std', 'val_rmse']]).all().all()
    fingerprint = sha(TRAIN)
    assert runs.data_version.eq(fingerprint).all(), 'Training dataset changed'
    selected = runs.loc[runs.notes.fillna('').str.contains('SELECTED FOR FINAL REFIT', regex=False)]
    assert len(selected) == 1, 'Exactly one training-selected configuration required'
    chosen = selected.iloc[0]
    family_winners = runs.loc[runs.groupby('model', sort=False).cv_rmse_mean.idxmin()]
    expected = family_winners.loc[family_winners.model.ne('Mean baseline')].sort_values(['val_rmse', 'run_id']).iloc[0]
    assert chosen.run_id == expected.run_id, 'Selection does not match training-only rule'
    rf_row = family_winners.loc[family_winners.model.eq('Random Forest')].iloc[0]
    name, params = chosen.model, json.loads(chosen.params_json)
    print(f'Locked selection: {chosen.run_id} {name} {params}', flush=True)
    print(f'Original fixed validation RMSE: {chosen.val_rmse:.9f}', flush=True)

    final = pipeline(name, params, counts).fit(train, train[TARGET])
    # Retain the same fixed-fit protocol as the report's OOB comparison.
    rf = pipeline('Random Forest', json.loads(rf_row.params_json), counts).fit(fit, fit[TARGET])
    oob_r2 = rf.named_steps['model'].oob_score_
    rf_val_r2 = r2_score(val[TARGET], rf.predict(val))
    baseline_mean = float(train[TARGET].mean())
    print(f'Final model refitted on {len(train)} training rows.', flush=True)

    # Save and check size before opening held-out data. Never load an untrusted file.
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL, compress=3)
    size = MODEL.stat().st_size
    assert size < 25_000_000, f'Model too large: {size} bytes'
    model_hash = sha(MODEL)
    restored = joblib.load(MODEL)  # Only the file just created by this script.
    assert restored.steps[0][1].func is build_features
    assert restored.steps[0][1].kw_args['freq_counts'] == counts

    test = pd.read_csv(TEST)
    assert len(test) == 2392 and test.order_id.is_unique
    assert not set(train.order_id).intersection(test.order_id)
    y = test[TARGET].to_numpy()
    # Use only the serving inputs, even though the source CSV contains outcomes.
    pred = final.predict(test[RAW_INPUTS])
    assert np.isfinite(pred).all()
    baseline_rmse = float(root_mean_squared_error(y, np.full(len(y), baseline_mean)))
    rmse = float(root_mean_squared_error(y, pred))
    mae = float(mean_absolute_error(y, pred))
    r2 = float(r2_score(y, pred))
    improvement = 100 * (1 - rmse / baseline_rmse)
    target_met = improvement >= 30
    rf_test_r2 = float(r2_score(y, rf.predict(test[RAW_INPUTS])))
    residual = y - pred
    residual_mean = float(np.mean(residual))
    residual_sd = float(np.std(residual, ddof=1))

    detail = test[['city', 'distance_km']].copy()
    detail['residual'] = residual
    by_city = [segment_row(str(c), g) for c, g in detail.groupby('city', sort=True)]
    assert len(by_city) == 5 and sum(r[1] for r in by_city) == len(test)
    d = detail.distance_km
    bands = [segment_row('Short (<= 3 km)', detail[d.le(3)]),
             segment_row('Medium (> 3 and <= 7 km)', detail[d.gt(3) & d.le(7)]),
             segment_row('Long (> 7 km)', detail[d.gt(7)]),
             segment_row('Distance missing', detail[d.isna()])]
    assert sum(r[1] for r in bands) == len(test)
    sds = [r[3] for r in bands[:3]]
    assert all(isinstance(s, float) for s in sds)
    if sds[0] < sds[1] < sds[2]:
        pattern = 'Residual spread increases monotonically with distance (a widening pattern). Longer routes need more conservative ETA ranges.'
    elif sds[0] > sds[1] > sds[2]:
        pattern = 'Residual spread decreases monotonically with distance; the bands do not support a widening pattern. Use observed segment errors rather than assuming long routes need wider ranges.'
    else:
        pattern = 'Residual spread is not monotonic across distance bands; the bands do not support a consistent widening pattern. Use observed segment errors rather than assuming a simple distance-based uncertainty rule.'
    worst_city = max(by_city, key=lambda r: r[2])
    worst_band = max((r for r in bands if r[1] > 0), key=lambda r: r[2])
    # Acceptance: reload the trusted artefact and predict five held-out rows.
    five = restored.predict(test[RAW_INPUTS].iloc[:5])
    reload_diff = float(np.max(np.abs(five - pred[:5])))
    np.testing.assert_allclose(five, pred[:5], rtol=0, atol=1e-9)

    final_row = chosen.to_dict()
    final_row.update(run_id='FINAL', test_rmse=rmse, test_mae=mae, test_r2=r2,
                     notes=f'Final refit on all {len(train)} training rows; source {chosen.run_id}; validation and CV copied from pre-refit configuration. Test reporting only.')
    output = pd.concat([runs, pd.DataFrame([final_row], columns=COLUMNS)], ignore_index=True)
    assert output.run_id.is_unique and len(output) == 79
    assert output.loc[output.run_id.eq('FINAL'), TEST_COLS].notna().all().all()
    assert output.loc[output.run_id.ne('FINAL'), TEST_COLS].isna().all().all()

    lines = [MARK.strip(), '',
        f'Locked model: **{name}**, source experiment `{chosen.run_id}`, parameters `{chosen.params_json}`. Refit on all {len(train)} non-imputed training orders; {len(test)} independent test orders used for reporting only.', '',
        *table(['Metric', 'Value'], [('Training-mean baseline prediction (min)', baseline_mean), ('Baseline test RMSE (min)', baseline_rmse), ('Selected fixed validation RMSE (min)', float(chosen.val_rmse)), ('FINAL test RMSE (min)', rmse), ('FINAL test MAE (min)', mae), ('FINAL test R-squared', r2), ('Test RMSE reduction (%)', improvement), ('Required reduction (%)', 30), ('Acceptance criterion', 'MET' if target_met else 'NOT MET')]), '',
        f'Random Forest reporting-only comparison (same 80% fixed-fit model): OOB R-squared {oob_r2:.6f}, validation R-squared {rf_val_r2:.6f}, test R-squared {rf_test_r2:.6f}. Neither this result nor the baseline test RMSE was used to select a model. Only the FINAL row has test metrics.', '',
        '## 9. Residual and segment analysis', '',
        f'Residual = actual minus predicted ETA. Mean residual: {residual_mean:.6f} min; sample residual standard deviation (ddof=1): {residual_sd:.6f} min. Positive residuals indicate underestimation.', '',
        '### By city', '', *table(['City', 'Orders', 'RMSE (min)', 'Residual SD (min)'], by_city), '',
        '### By original distance', '', *table(['Distance segment', 'Orders', 'RMSE (min)', 'Residual SD (min)'], bands), '',
        'Missing original distances are excluded from the three bands and reported separately, even though the fitted pipeline imputes missing inputs.', '', pattern, '',
        f'On this synthetic test set, a typical estimate is off by about {mae:.2f} minutes in absolute error; RMSE is {rmse:.2f} minutes and penalises larger misses. Communicate estimates as approximate, not guaranteed delivery times.', '',
        '### Limitations', '',
        'The data are synthetic, and the model assumes kitchen preparation estimates and rider workload are available at prediction time; real-world traffic, changing operational conditions and unavailable inputs could reduce accuracy. '
        f'The least reliable city by RMSE is {worst_city[0]} ({worst_city[2]:.2f} min) and the least reliable distance segment is {worst_band[0]} ({worst_band[2]:.2f} min, n={worst_band[1]}); segment sizes and synthetic conditions limit generalisation.', '',
        '## 10. Saved pipeline and verification', '',
        f'Artifact: `{MODEL.as_posix()}`; size {size} bytes ({size/1_000_000:.6f} MB, limit 25 MB). SHA-256: `{model_hash}`.', '',
        f'Training data SHA-256: `{fingerprint}`. The saved FunctionTransformer retains the training restaurant counts. The pipeline also depends on the committed restaurant catalog and importable `src/features.py`; run from repository root.', '',
        *table(['Order ID', 'Predicted ETA (min)', 'Reloaded ETA (min)'], [(int(test.order_id.iloc[i]), float(pred[i]), float(five[i])) for i in range(5)]), '',
        f'Maximum absolute prediction difference after reloading: {reload_diff:.12g} min (tolerance 1e-9). Never load a joblib or pickle model from an untrusted source; deserialization can execute arbitrary code.', '',
        'Reproduce: run `python scripts/partB_eta.py --jobs 2` for training-only selection, then `python scripts/partB_eta_finalize.py` for final reporting. Run from repository root with PYTHONPATH set to the root.', '']
    report = REPORT.read_text(encoding='utf-8').split(MARK)[0].rstrip()
    assert '## 7. Experiment tracking' in report, 'Training report missing'
    report = report.replace('All test metrics remain blank until final reporting.', 'All non-FINAL experiment rows retain blank test metrics; section 8 contains final reporting.')
    report = report.replace('Held-out test results and the final saved pipeline are added during final evaluation.', 'Held-out test results and the final saved pipeline are documented in sections 8–10.')
    output.to_csv(LOG, index=False, lineterminator='\n')
    REPORT.write_text(report + '\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')

    print(f'Test rows: {len(test)}\nBaseline test RMSE: {baseline_rmse:.6f}\nFINAL test RMSE: {rmse:.6f}\nFINAL test MAE: {mae:.6f}\nFINAL test R2: {r2:.6f}\nRMSE reduction: {improvement:.6f}%\n30% target: {"MET" if target_met else "NOT MET"}')
    print(f'RF OOB R2: {oob_r2:.6f}; validation R2: {rf_val_r2:.6f}; test R2: {rf_test_r2:.6f}')
    print(f'Residual mean: {residual_mean:.6f}; residual SD: {residual_sd:.6f}')
    for row in by_city + bands:
        print('Segment:', *row)
    print(pattern)
    print(f'Model size: {size} bytes; SHA-256: {model_hash}')
    print('Reloaded five predictions:', five.tolist(), '; max difference:', reload_diff)
    print('Experiment rows:', len(output), '; FINAL rows:', int(output.run_id.eq('FINAL').sum()))
    print('Saved:', MODEL, LOG, REPORT)
    print('FINAL REPORTING COMPLETE. No model selection used test data.')
    if not target_met:
        print('WARNING: 30% test target not met; report honestly. Do not tune on the test set.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        finalize()
