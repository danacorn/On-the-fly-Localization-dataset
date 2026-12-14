"""Resolve one top-level experiment preset and check its explicitly owned sections."""
import json
import math
from pathlib import Path
from copy import deepcopy

from .training_controls import DEFAULTS, validate_controls

ROOT = Path(__file__).resolve().parent
SECTIONS = ( 'model', 'loss', 'training', 'evaluation', 'logging')


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'{path}: duplicate key {key!r}')
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def check_keys(obj, keys, where):
    missing = set(keys) - obj.keys()
    unknown = obj.keys() - set(keys)
    if missing or unknown:
        raise ValueError(f'{where}: missing {sorted(missing)}, unknown {sorted(unknown)}')


def load_run(path):
    path = Path(path).resolve()
    run = read_json(path)
    selectors = set(run) & {'plan', 'preset'}
    if len(selectors) != 1:
        raise ValueError('A training example requires one preset or plan file')
    check_keys(run, (*SECTIONS, *selectors, 'paths', 'name', 'mode', 'output_root', 'checkpoint'), str(path))
    refs = {k: (path.parent / run[k]).resolve() for k in SECTIONS}
    cfg = {**run, **{k: read_json(v) for k, v in refs.items()}}
    for key in ('output_root', 'checkpoint', 'paths', 'plan'):
        if cfg.get(key) is not None:
            cfg[key] = str((path.parent / cfg[key]).resolve())
    for k in ('model', 'loss'):
        check_keys(cfg[k], ('factory', 'kwargs'), k)
    required = set(read_json(ROOT/'configs/training/default.json')) - DEFAULTS.keys()
    provided = cfg['training']
    if not required <= provided.keys() or provided.keys() - required - DEFAULTS.keys():
        raise ValueError(f'training: missing {sorted(required - provided.keys())}, '
                         f'unknown {sorted(provided.keys() - required - DEFAULTS.keys())}')
    cfg['training'] = DEFAULTS | provided
    check_keys(cfg['logging'], ('mode','project','entity'), 'logging')
    cfg['section_files'] = {k: str(v) for k, v in refs.items()}
    locata = cfg['evaluation']['locata']
    if locata['root'] is not None:
        locata['root'] = str((refs['evaluation'].parent / Path(locata['root']).expanduser()).resolve())
    if cfg['mode'] not in ('train', 'test', 'train_test'):
        raise ValueError('mode must be train, test or train_test')
    if not cfg['name'] or cfg['name'] in ('.', '..') or Path(cfg['name']).name != cfg['name']:
        raise ValueError('name must be a single directory name')
    for k in ('epochs','microbatch_size','accumulate_loader_batches','eval_microbatch_size','cpu_threads'):
        if type(cfg['training'][k]) is not int or cfg['training'][k] < 1:
            raise ValueError(f'training.{k} must be a positive integer')
    t = cfg['training']
    for key in ('allow_tf32', 'deterministic'):
        if type(t[key]) is not bool:
            raise ValueError(f'training.{key} must be true or false')
    if type(t['seed']) is not int or not 0 <= t['seed'] < 2**32:
        raise ValueError('training.seed must be an unsigned 32-bit integer')
    for key in ('learning_rate', 'weight_decay', 'clip_grad_norm'):
        if key == 'clip_grad_norm' and t[key] is None:
            continue
        if type(t[key]) not in (float, int) or not math.isfinite(t[key]):
            raise ValueError(f'training.{key} must be a finite number')
    if t['precision'] not in ('fp32','bf16','fp16') or t['learning_rate'] <= 0 or t['weight_decay'] < 0:
        raise ValueError('Check precision, learning_rate and weight_decay')
    if t['clip_grad_norm'] is not None and t['clip_grad_norm'] <= 0:
        raise ValueError('clip_grad_norm must be positive or null')
    validate_controls(t)
    if cfg['logging']['mode'] not in ('disabled','offline','online'):
        raise ValueError('logging.mode must be disabled, offline or online')
    if cfg['logging']['mode'] != 'disabled' and not cfg['logging']['project']:
        raise ValueError('Set logging.project to your W&B project')
    return cfg


def load_data_plan(cfg, *, paths=None, plan_file=None):
    from data_library import DataPlan
    if plan_file is not None:
        return DataPlan.from_file(plan_file, paths=paths)
    if paths is None:
        paths = cfg['paths']
    if 'plan' in cfg:
        return DataPlan.from_file(cfg['plan'], paths=paths)
    return DataPlan(cfg['preset'], paths=paths)


def apply_plan_options(cfg, plan):
    """Resolve training-example options owned by the data plan."""
    cfg = deepcopy(cfg)
    cfg['training'].update(plan.training)
    cfg['evaluation'].update(plan.evaluation)
    if plan.paths.locata:
        cfg['evaluation']['locata']['root'] = plan.paths.locata
    return cfg
