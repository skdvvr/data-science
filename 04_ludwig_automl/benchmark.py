"""Train Ludwig/LightAutoML on CatBoost's features and saved CV folds."""
import argparse
import gc
import json
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from benchmark_utils import run_info, signature
from pipeline import ROOT, load_pickle, save_json

MODELS = ('catboost', 'ludwig', 'lightautoml')


def probability(values, size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != size or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Expected one finite probability in [0, 1] per row')
    return values


def ludwig_probability(predictions, size):
    # Transported_probability is confidence in the predicted class, NOT P(True).
    return probability(np.asarray(predictions['Transported_probabilities'].tolist())[:, 1], size)


def fit_ludwig(x, y, valid, valid_y, test, cats, config, seed, folder):
    from ludwig.api import LudwigModel
    import torch

    torch.set_num_threads(config['cpu_threads'])
    model_config = {
        'model_type': 'ecd',
        'input_features': [
            {'name': col, 'type': 'category' if col in cats else 'number'} for col in x
        ],
        'output_features': [{'name': 'Transported', 'type': 'binary'}],
        'combiner': {'type': 'concat', 'num_fc_layers': 2, 'output_size': config['hidden_size']},
        'trainer': {'epochs': config['epochs'], 'batch_size': config['batch_size'],
                    'learning_rate': config['learning_rate'], 'early_stop': config['early_stop'],
                    'validation_field': 'Transported', 'validation_metric': 'accuracy'},
    }
    save_json(folder / 'config.json', model_config)
    model = LudwigModel(config=model_config, backend='local', gpus=-1)
    model.train(training_set=x.assign(Transported=y.astype(bool)),
                validation_set=valid.assign(Transported=valid_y.astype(bool)),
                output_directory=str(folder), random_seed=seed,
                skip_save_processed_input=True, skip_save_progress=True, skip_save_log=True)
    valid_predictions, _ = model.predict(dataset=valid)
    test_predictions, _ = model.predict(dataset=test)
    return (ludwig_probability(valid_predictions, len(valid)),
            ludwig_probability(test_predictions, len(test)))


def fit_lightautoml(x, y, valid, valid_y, test, cats, config, seed, folder):
    import joblib
    from lightautoml.automl.presets.tabular_presets import TabularAutoML
    from lightautoml.tasks import Task

    model = TabularAutoML(
        task=Task('binary', metric='accuracy'), timeout=config['timeout_per_fold'],
        cpu_limit=config['cpu_threads'], gpu_ids='',
        general_params={'use_algos': config['use_algos']},
        reader_params={'random_state': seed, 'n_jobs': config['cpu_threads']},
    )
    # Explicit validation preserves the existing folds; no new random CV is made.
    roles = {'target': 'Transported', 'category': cats}
    predictions = model.fit_predict(x.assign(Transported=y), roles=roles,
                                    valid_data=valid.assign(Transported=valid_y), verbose=1)
    valid_probability = probability(predictions.data, len(valid))
    test_probability = probability(model.predict(test).data, len(test))
    joblib.dump(model, folder / 'model.joblib')
    return valid_probability, test_probability


def train(name, params):
    data, features = load_pickle('prepared.pkl'), load_pickle('features.pkl')
    x, test, y = features['x'], features['test'], data['y']
    config = params['benchmark'][name]
    if name not in ('ludwig', 'lightautoml'):
        raise ValueError('CatBoost is trained by pipeline.py train')
    out = ROOT / 'artifacts' / 'benchmark' / name
    models = ROOT / 'benchmark_models' / name
    # Invalidate old results first: an interrupted run cannot look like a new success.
    for folder in (out, models):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    oof = np.full(len(y), np.nan)
    test_probability = np.zeros(len(test))
    seen = np.zeros(len(y), dtype=int)
    scores = []
    start = perf_counter()
    for fold, (a, b) in enumerate(data['folds'], 1):
        if np.intersect1d(a, b).size:
            raise ValueError('Train and validation indices overlap')
        folder = models / f'fold_{fold}'
        folder.mkdir()
        fold_start = perf_counter()
        valid_p, test_p = globals()[f'fit_{name}'](
            x.iloc[a].copy(), y[a], x.iloc[b].copy(), y[b], test.copy(),
            features['cats'], config, params['prepare']['seed'] + fold, folder)
        oof[b] = probability(valid_p, len(b))
        seen[b] += 1
        test_probability += probability(test_p, len(test)) / len(data['folds'])
        score = float(accuracy_score(y[b], oof[b] >= 0.5))
        scores.append({'fold': fold, 'accuracy': score,
                       'fit_predict_seconds': perf_counter() - fold_start})
        print(f'{name} fold {fold}: accuracy={score:.5f}', flush=True)
        gc.collect()
    if not (seen == 1).all():
        raise ValueError('Every training row must be validated exactly once')
    elapsed = perf_counter() - start
    pd.DataFrame({'PassengerId': data['train'].PassengerId, 'Actual': y,
                  'OOF_probability': probability(oof, len(y))}).to_csv(out / 'oof_predictions.csv', index=False)
    pd.DataFrame({'PassengerId': data['test'].PassengerId,
                  'Probability': test_probability}).to_csv(out / 'test_probabilities.csv', index=False)
    pd.DataFrame(scores).to_csv(out / 'cv_scores.csv', index=False)
    save_json(out / 'run.json', run_info(ROOT, name, params, elapsed))


def source_dir(name):
    return ROOT / 'artifacts' / ('training' if name == 'catboost' else f'benchmark/{name}')


def evaluate(name):
    data = load_pickle('prepared.pkl')
    source = source_dir(name)
    run = json.loads((source / 'run.json').read_text())
    if run['model'] != name or run['data_signature'] != signature(ROOT):
        raise ValueError(f'{name}: stale training artifacts; rerun the DVC training stage')
    oof = pd.read_csv(source / 'oof_predictions.csv')
    test = pd.read_csv(source / 'test_probabilities.csv')
    y = data['y']
    if (not oof.PassengerId.equals(data['train'].PassengerId)
            or not test.PassengerId.equals(data['test'].PassengerId)
            or not np.array_equal(oof.Actual.to_numpy(), y)):
        raise ValueError(f'{name}: predictions do not match prepared data')
    p = probability(oof.OOF_probability, len(y))
    test_p = probability(test.Probability, len(data['test']))
    scores = pd.read_csv(source / 'cv_scores.csv')
    if scores.fold.tolist() != list(range(1, len(data['folds']) + 1)):
        raise ValueError(f'{name}: unexpected fold list')
    for (_, b), score in zip(data['folds'], scores.accuracy):
        if not np.isclose(score, accuracy_score(y[b], p[b] >= 0.5)):
            raise ValueError(f'{name}: fold scores disagree with predictions')
    metrics = {'oof_accuracy_05': float(accuracy_score(y, p >= 0.5)),
               'oof_roc_auc': float(roc_auc_score(y, p)),
               'oof_log_loss': float(log_loss(y, p)),
               'cv_accuracy_mean': float(scores.accuracy.mean()),
               'cv_accuracy_std': float(scores.accuracy.std(ddof=0)),
               'fit_predict_seconds': run['fit_predict_seconds'],
               'folds': len(scores)}
    out = ROOT / 'results' / 'benchmark' / name
    out.mkdir(parents=True, exist_ok=True)
    submission = data['sample_submission'].copy()
    submission['Transported'] = test_p >= 0.5
    submission.to_csv(out / 'submission.csv', index=False)
    for filename in ('oof_predictions.csv', 'test_probabilities.csv', 'cv_scores.csv', 'run.json'):
        shutil.copy2(source / filename, out / filename)
    save_json(out / 'metrics.json', metrics)
    print(json.dumps({name: metrics}, indent=2))


def compare():
    rows = []
    for name in MODELS:
        source = ROOT / 'results' / 'benchmark' / name
        run = json.loads((source / 'run.json').read_text())
        if run['model'] != name or run['data_signature'] != signature(ROOT):
            raise ValueError(f'{name}: comparison data or folds differ; rerun DVC')
        rows.append({'model': name, **json.loads((source / 'metrics.json').read_text())})
    frame = pd.DataFrame(rows).sort_values('oof_accuracy_05', ascending=False)
    frame.to_csv(ROOT / 'results' / 'benchmark' / 'comparison.csv', index=False)
    save_json(ROOT / 'results' / 'benchmark' / 'comparison.json',
              {row['model']: {k: v for k, v in row.items() if k != 'model'} for row in rows})
    print(frame.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate', 'compare'))
    parser.add_argument('model', nargs='?', choices=MODELS)
    args = parser.parse_args()
    if args.action == 'compare':
        compare()
    elif args.model is None:
        parser.error('train/evaluate requires a model name')
    elif args.action == 'train':
        params = yaml.safe_load((ROOT / 'params.yaml').read_text())
        train(args.model, params)
    else:
        evaluate(args.model)


if __name__ == '__main__':
    main()
