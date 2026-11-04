from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from torch import Tensor

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

def jsonable(v):
    if isinstance(v, Tensor):
        v = v.detach().cpu().item() if v.numel() == 1 else v.detach().cpu().tolist()

    if isinstance(v, np.generic):
        v = v.item()

    if isinstance(v, bool):
        return v

    if isinstance(v, float):
        return v if math.isfinite(v) else None

    return v

def running_mean(values, window = None):
    values = np.asarray(values, dtype = float)
    if exists(window) and 0 < window < len(values):
        values = values[-window:]
    return float(values.mean()) if len(values) else float('nan')

# rolling scalars - for quantities updated every step

class RunningMean:
    def __init__(self, momentum = None):
        self.momentum = momentum
        self.value = None
        self.count = 0

    def update(self, x):
        x = float(x)
        self.count += 1

        if not exists(self.value):
            self.value = x
        elif exists(self.momentum):
            self.value = self.momentum * self.value + (1. - self.momentum) * x
        else:
            self.value += (x - self.value) / self.count

        return self.value

# episodes - records per episode, plus per step running means
# success rate alone is not a measure of progress under an adaptive curriculum
# (the curriculum is *aimed* at keeping it near the target), so success is also
# binned by difficulty, which is where progress actually shows up

class EpisodeAccumulator:
    def __init__(self, difficulty_edges = None, num_difficulty_buckets = 4):
        self.difficulty_edges = difficulty_edges
        self.num_difficulty_buckets = num_difficulty_buckets
        self.episodes = 0
        self.records = {}
        self.step_means = {}

    def add_episode(self, **record):
        self.episodes += 1
        for key, value in record.items():
            self.records.setdefault(key, []).append(float(value))

    def add_steps(self, **values):
        for key, value in values.items():
            self.step_means.setdefault(key, RunningMean()).update(value)

    def snapshot(self, clear = True):
        out = dict(episodes = self.episodes)

        for key, values in self.records.items():
            out[f'mean_{key}'] = running_mean(values)

        successes = self.records.get('success')
        difficulties = self.records.get('difficulty')

        if exists(successes):
            out['success_rate'] = running_mean(successes)

            if exists(difficulties) and len(successes) == len(difficulties):
                out.update(difficulty_binned_success(difficulties, successes, self.difficulty_edges, self.num_difficulty_buckets))

        for key, mean in self.step_means.items():
            out[f'step_mean_{key}'] = mean.value

        if clear:
            self.episodes = 0
            self.records = {key: [] for key in self.records}
            self.step_means = {key: RunningMean(momentum = mean.momentum) for key, mean in self.step_means.items()}

        return out

def difficulty_binned_success(difficulties, successes, edges = None, num_buckets = 4):
    # success rate conditioned on difficulty - the psychometric curve of practice

    difficulties = np.asarray(difficulties, dtype = float)
    successes = np.asarray(successes, dtype = float)

    if len(difficulties) < 2:
        return {}

    if not exists(edges):
        quantiles = np.linspace(0., 1., num_buckets + 1)
        edges = np.unique(np.quantile(difficulties, quantiles))

    if len(edges) < 2:
        return {}

    indices = np.clip(np.digitize(difficulties, edges[1:-1]), 0, len(edges) - 2)

    out = {}
    for bucket in range(len(edges) - 1):
        mask = indices == bucket
        if not mask.any():
            continue

        out[f'difficulty_bucket_{bucket}_mean'] = float(difficulties[mask].mean())
        out[f'success_at_difficulty_bucket_{bucket}'] = float(successes[mask].mean())
        out[f'episodes_at_difficulty_bucket_{bucket}'] = int(mask.sum())

    return out

# curriculum - statistics over a success guided sampling bank
# works against any object exposing success_rates / counts / probs (the SGSSampler interface)

def curriculum_stats(
    sampler,
    difficulty = None,
    target = 0.5,
    band = 0.2,
    mastered_threshold = 0.8,
    impossible_threshold = 0.2
):
    p = np.asarray(sampler.success_rates, dtype = float)
    counts = np.asarray(sampler.counts, dtype = float)
    probs = np.asarray(sampler.probs, dtype = float)

    visited = counts > 0
    finite = ~np.isnan(p)

    out = dict(
        bank_size = len(p),
        visited = int(visited.sum()),
        unvisited = int((~visited).sum())
    )

    # note - the calendar: among visited configs, how the bank splits across
    # mastered / frontier / impossible, and how well the frontier is calibrated

    if visited.any():
        pv = p[visited]

        out['mean_success'] = float(np.nanmean(pv))
        out['mastered_frac'] = float((pv >= mastered_threshold).mean())
        out['frontier_frac'] = float(((pv > impossible_threshold) & (pv < mastered_threshold)).mean())
        out['impossible_frac'] = float((pv <= impossible_threshold).mean())

        # proposer calibration - how close the frontier is held to the target

        out['calibration_regret'] = float(np.abs(pv - target).mean())
        out['meta_reward'] = float(np.clip(1. - np.abs(pv - target) / band, 0., 1.).mean())

    # effective number of configs the sampler is drawing from - collapses when the curriculum degenerates

    entropy = float(-(probs * np.log(np.clip(probs, 1e-12, None))).sum())
    out['sampling_entropy'] = entropy
    out['effective_configs'] = float(np.exp(entropy))

    if exists(difficulty):
        d = np.asarray(difficulty, dtype = float)
        frontier = visited & finite & (p > impossible_threshold) & (p < mastered_threshold)

        out['frontier_difficulty'] = float(d[frontier].mean()) if frontier.any() else None
        out['competence_point'] = competence_point(d, p, counts, target = target)

    return out

def competence_point(difficulty, success_rates, counts = None, target = 0.5, num_bins = 8):
    # the difficulty at which success crosses the target - the number to watch under an adaptive curriculum
    # raw success rate is pinned near the target by design, the crossing point is free to move

    d = np.asarray(difficulty, dtype = float)
    p = np.asarray(success_rates, dtype = float)
    c = np.ones_like(d) if not exists(counts) else np.asarray(counts, dtype = float)

    valid = (c > 0) & ~np.isnan(p)
    if valid.sum() < 2:
        return None

    d, p, c = d[valid], p[valid], c[valid]

    lo, hi = d.min(), d.max()
    if hi - lo < 1e-8:
        return float(lo)

    edges = np.linspace(lo, hi, num_bins + 1)
    indices = np.clip(np.digitize(d, edges[1:-1]), 0, num_bins - 1)

    centers, rates = [], []
    for bucket in range(num_bins):
        mask = indices == bucket
        if not mask.any():
            continue

        weights = c[mask]
        centers.append(float((d[mask] * weights).sum() / weights.sum()))
        rates.append(float((p[mask] * weights).sum() / weights.sum()))

    if len(centers) < 2:
        return None

    order = np.argsort(centers)
    centers, rates = np.asarray(centers)[order], np.asarray(rates)[order]

    # first descending crossing of the target

    for i in range(len(centers) - 1):
        p0, p1 = rates[i], rates[i + 1]
        crossed = (p0 - target) * (p1 - target) <= 0.
        if not crossed or p1 > p0:
            continue

        fraction = 0. if p1 == p0 else (target - p0) / (p1 - p0)
        return float(centers[i] + fraction * (centers[i + 1] - centers[i]))

    return None

# statistics helpers for the report

def bootstrap_ci(values, num_samples = 2000, alpha = 0.05, seed = 0, stat = np.mean):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype = float)
    if len(values) == 0:
        return None, None, None

    point = float(stat(values))
    if len(values) == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size = (num_samples, len(values)), replace = True)
    stats = np.array([stat(draw) for draw in draws])

    lo, hi = np.quantile(stats, [alpha / 2, 1. - alpha / 2])
    return float(lo), float(hi), point

# run logging - one directory per run, a manifest plus an append only jsonl

class RunLogger:
    def __init__(self, run_dir, config = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents = True, exist_ok = True)

        self.path = self.run_dir / 'metrics.jsonl'
        self.file = open(self.path, 'w')

        manifest = dict(
            run = self.run_dir.name,
            created = time.strftime('%Y-%m-%dT%H:%M:%S'),
            git_sha = git_sha(),
            config = config or {}
        )

        with open(self.run_dir / 'manifest.json', 'w') as f:
            json.dump(manifest, f, indent = 2)

    def log(self, step, kind = 'train', **scalars):
        row = dict(step = int(step), kind = kind)
        row.update({key: jsonable(value) for key, value in scalars.items()})

        self.file.write(json.dumps(row) + '\n')
        self.file.flush()

    def close(self):
        self.file.close()

def git_sha():
    try:
        return subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output = True, text = True, timeout = 5
        ).stdout.strip() or None
    except Exception:
        return None

# reading runs back

@dataclass
class Run:
    name: str
    path: Path
    manifest: dict = field(default_factory = dict)
    rows: list = field(default_factory = list)

    @property
    def arm(self):
        return self.manifest.get('arm') or (self.manifest.get('config') or {}).get('arm') or self.name.split('_seed')[0]

    @property
    def seed(self):
        config = self.manifest.get('config') or {}
        return self.manifest.get('seed', config.get('seed'))

    def series(self, kind, key):
        steps, values = [], []

        for row in self.rows:
            if row.get('kind') != kind or key not in row:
                continue

            value = row[key]
            if value is None:
                continue

            steps.append(row.get('step', 0))
            values.append(float(value))

        return np.asarray(steps, dtype = float), np.asarray(values, dtype = float)

def load_runs(root):
    root = Path(root)
    runs = []

    candidates = [root] if (root / 'metrics.jsonl').exists() else sorted(p for p in root.iterdir() if p.is_dir())

    for path in candidates:
        metrics = path / 'metrics.jsonl'
        if not metrics.exists():
            continue

        rows = []
        for line in metrics.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))

        manifest = {}
        manifest_path = path / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())

        runs.append(Run(name = path.name, path = path, manifest = manifest, rows = rows))

    return runs

def group_by_arm(runs):
    arms = {}
    for run in runs:
        arms.setdefault(run.arm, []).append(run)
    return arms
