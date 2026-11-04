from __future__ import annotations

from collections import deque
from copy import deepcopy

import numpy as np
import torch

from env_ssl_wrapper import SGSSampler, sgs_score_fn

from selfplay2perfect.metrics import curriculum_stats

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

# wilson score interval - a bernoulli rate with as few as one attempt

def wilson_bounds(successes, counts, z = 1.96):
    successes, counts = successes.float(), counts.float()

    n = counts.clamp(min = 1.)
    p = successes / n

    z2 = z * z
    denom = 1. + z2 / n
    center = (p + z2 / (2. * n)) / denom
    half = (z / denom) * (p * (1. - p) / n + z2 / (4. * n * n)).clamp(min = 0.).sqrt()

    lo = (center - half).clamp(0., 1.)
    hi = (center + half).clamp(1e-6, 1.)

    # exact boundaries - zero successes cannot certify anything, all successes are a sure thing

    lo = torch.where(successes <= 0, torch.zeros_like(lo), lo)
    hi = torch.where(successes >= counts, torch.ones_like(hi), hi)

    unvisited = counts <= 0
    lo = torch.where(unvisited, torch.zeros_like(lo), lo)
    hi = torch.where(unvisited, torch.ones_like(hi), hi)

    return lo, hi

# a success guided sampler with two memories
#  - the sampler's own short window - where the frontier is right now (fast tracking)
#  - a longer mastery window - what the agent can do reliably (enough evidence for a confidence bound)

class SelfCertifiedSampler(SGSSampler):
    def __init__(self, *args, mastery_window = 64, **kwargs):
        self.mastery_window = mastery_window
        super().__init__(*args, **kwargs)
        self.mastery_history = [deque(maxlen = mastery_window) for _ in self.configs]

    def update(self, config_ids, successes):
        super().update(config_ids, successes)

        ids = np.asarray(config_ids).reshape(-1)
        vals = np.asarray(successes).astype(np.float32).reshape(-1)

        for index_raw, value in zip(ids, vals):
            index = int(index_raw)
            if 0 <= index < len(self.mastery_history):
                self.mastery_history[index].append(float(value))

    def add_config(self, config, init_p = None, group = None):
        index = super().add_config(config, init_p, group = group)

        initial = deque([float(init_p)], maxlen = self.mastery_window) if init_p is not None else deque(maxlen = self.mastery_window)
        self.mastery_history.append(initial)

        return index

# self certified adversarial curriculum
#
# the adversary and the achiever are the same agent at different times - the adversary proposes
# initial states (or goals), the achiever must convert them into reliable behavior
#
# the adversarial objective
#     max difficulty(c)  subject to  certified(c) and not mastered(c)
# where
#     certified(c) - the agent has ever succeeded on c (wilson lower bound > 0 over recent attempts)
#                    the agent's own lucky rollouts are the feasibility certificate, so the adversary
#                    cannot propose impossible challenges
#     mastered(c)  - the agent succeeds on c reliably (wilson lower bound >= mastery threshold)
#                    the adversary cannot retreat to trivial challenges either, since a mastered
#                    challenge no longer counts as frontier and gets replaced by a hardened child
#
# the equilibrium is the statement we want - at convergence no certified unmastered challenge is left,
# so the single agent executes everything it has ever demonstrated, reliably, at the furthest
# difficulty it has ever reached
#
# the undirected alternatives degenerate in the two obvious ways - maximizing agent failure gives an
# all impossible bank (no gradient), and tracking a fixed success rate leaves the agent at p ~ target
# forever (no perfection)

class SelfCertifiedAdversary:
    def __init__(
        self,
        configs,
        difficulty_of,
        make_harder,
        make_easier = None,
        *,
        target = 0.3,
        kappa = 3.,
        eps = 0.06,
        window = 10,
        unvisited_weight = 0.4,
        uniform_prob = 0.1,
        pressure = 1.,
        mastery_window = 64,
        mastery_threshold = 0.8,
        impossible_threshold = 0.15,
        min_attempts = 32,
        min_difficulty = None,
        max_difficulty = float('inf'),
        max_configs = 1024,
        seed = 0
    ):
        self.configs = [deepcopy(c) for c in configs]
        self.difficulty_of = difficulty_of
        self.make_harder = make_harder
        self.make_easier = make_easier
        self.rng = np.random.default_rng(seed)

        self.target = target
        self.kappa = kappa
        self.eps = eps
        self.unvisited_weight = unvisited_weight
        self.pressure = pressure
        self.mastery_window = mastery_window
        self.mastery_threshold = mastery_threshold
        self.impossible_threshold = impossible_threshold
        self.min_attempts = min_attempts
        self.min_difficulty = default(min_difficulty, float('-inf'))
        self.max_difficulty = max_difficulty
        self.max_configs = max_configs

        self.difficulty = torch.tensor([difficulty_of(c) for c in self.configs], dtype = torch.float32)
        self.hardened = torch.zeros(len(self.configs), dtype = torch.bool)
        self.softened = torch.zeros(len(self.configs), dtype = torch.bool)

        # sampling is success guided - frontier challenges carry the practice, harder ones carry more pressure

        self.sampler = SelfCertifiedSampler(
            configs = self.configs,
            window = window,
            uniform_prob = uniform_prob,
            score_fn = self.score_fn,
            mastery_window = mastery_window,
            seed = seed
        )

    # the adversary's sampling preference - frontier kernel, tilted towards harder challenges
    # (the frontier tells the agent what to work on, the pressure tells it where to go next)

    def score_fn(self, p, counts, step):
        frontier = sgs_score_fn(
            p,
            counts,
            target = self.target,
            kappa = self.kappa,
            eps = self.eps,
            unvisited_weight = self.unvisited_weight
        )

        normalized_difficulty = self.difficulty / self.difficulty.max().clamp(min = 1e-8)
        return frontier * (1. + self.pressure * normalized_difficulty)

    # recent attempt statistics - the mastery window, long enough for a confidence bound to mean something

    def recent_stats(self):
        history = self.sampler.mastery_history
        counts = torch.tensor([len(h) for h in history], dtype = torch.float32)
        successes = torch.tensor([float(sum(h)) for h in history], dtype = torch.float32)
        return successes, counts

    def certified(self):
        successes, counts = self.recent_stats()
        return (counts > 0) & (successes > 0)

    def mastery_fraction(self):
        # of what the agent has demonstrated it can do at all, how much can it do reliably

        successes, counts = self.recent_stats()
        certified = (counts > 0) & (successes > 0)
        lo, _ = wilson_bounds(successes, counts)

        mastered = certified & (lo >= self.mastery_threshold)
        denom = int(certified.sum())
        return float(mastered.sum()) / denom if denom > 0 else float('nan')

    def objective(self):
        # the adversary's achieved objective - the hardest challenge the agent has ever touched, that
        # it cannot yet do reliably

        successes, counts = self.recent_stats()
        lo, _ = wilson_bounds(successes, counts)

        frontier = (counts > 0) & (successes > 0) & (lo < self.mastery_threshold)
        if not frontier.any():
            return float('nan')

        return float(self.difficulty[frontier].max())

    # the adversary's moves - harden what is mastered, soften what is impossible

    def refresh(self):
        successes, counts = self.recent_stats()
        lo, hi = wilson_bounds(successes, counts)

        enough = counts >= self.min_attempts

        to_harden = (enough & (lo >= self.mastery_threshold) & ~self.hardened)
        to_soften = (enough & (hi <= self.impossible_threshold) & ~self.softened)

        hardened, softened, dropped = 0, 0, 0

        for index in to_harden.nonzero().flatten().tolist():
            self.hardened[index] = True
            added = self.add_child(self.make_harder, self.configs[index], self.difficulty[index])
            hardened += added

        for index in to_soften.nonzero().flatten().tolist():
            self.softened[index] = True
            if not exists(self.make_easier):
                continue
            added = self.add_child(self.make_easier, self.configs[index], self.difficulty[index])
            softened += added

            if added == 0:
                dropped += 1

        return dict(hardened = hardened, softened = softened, dropped = dropped)

    def add_config(self, config, init_p = None):
        if len(self.configs) >= self.max_configs:
            return 0

        if not exists(config):
            return 0

        difficulty = self.difficulty_of(config)

        if not (self.min_difficulty <= difficulty <= self.max_difficulty):
            return 0

        self.configs.append(deepcopy(config))
        self.sampler.add_config(config, init_p = init_p)

        self.difficulty = torch.cat((self.difficulty, torch.tensor([difficulty], dtype = torch.float32)))
        self.hardened = torch.cat((self.hardened, torch.tensor([False])))
        self.softened = torch.cat((self.softened, torch.tensor([False])))

        return 1

    def add_child(self, make, parent, difficulty):
        if len(self.configs) >= self.max_configs:
            return 0

        child = make(deepcopy(parent), self.rng)

        if not exists(child):
            return 0

        return self.add_config(child)

    # logging

    def stats(self):
        out = curriculum_stats(self.sampler, difficulty = self.difficulty.tolist(), target = self.target)

        successes, counts = self.recent_stats()
        out.update(
            certified = int(((counts > 0) & (successes > 0)).sum()),
            mastery_fraction = self.mastery_fraction(),
            objective = self.objective()
        )

        return out
