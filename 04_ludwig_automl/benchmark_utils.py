"""Provenance shared by all three benchmark trainers."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import platform


def signature(root):
    return {name: hashlib.sha256((root / 'artifacts' / name).read_bytes()).hexdigest()
            for name in ('prepared.pkl', 'features.pkl')}


def run_info(root, model, params, elapsed):
    versions = {}
    for package in ('numpy', 'pandas', 'scikit-learn', 'catboost', 'ludwig', 'lightautoml', 'torch'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return {'model': model, 'data_signature': signature(root),
            'fit_predict_seconds': elapsed, 'python': platform.python_version(),
            'versions': versions, 'params': params}
