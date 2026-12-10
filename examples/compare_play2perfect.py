from __future__ import annotations

import json
from pathlib import Path

import fire

from selfplay2perfect.play_supermimic import save_method_comparison_plot


def _first_crossing(hist: list[dict], key: str, thresh: float, *, minimize: bool = False):
    for h in hist:
        if key not in h:
            continue
        v = h[key]
        if (v <= thresh) if minimize else (v >= thresh):
            return int(h['env_steps']), float(h.get('elapsed_s', 0.0)), float(v)
    return None


def compare(*run_specs: str, out: str = 'runs/comparison.png'):
    assert len(run_specs) >= 2, 'pass at least two `label=path/to/metrics.json` arguments'

    runs: dict[str, list[dict]] = {}
    for spec in run_specs:
        label, path_str = spec.split('=', 1) if '=' in spec else (Path(spec).parent.name, spec)
        runs[label.strip()] = json.loads(Path(path_str).read_text())['history']

    out_path = Path(out)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    save_method_comparison_plot(runs, out_path)

    print(f'saved {out_path}\n')
    print(f'{"run":36s} | {"steps":>8s} | {"time":>6s} | {"peak ret":>8s} | {"peak lift":>9s} | {"best pos":>8s} | {"best 6d hit":>11s}')
    print('-' * 105)
    for label, hist in runs.items():
        print(
            f'{label:36s} | {hist[-1]["env_steps"]:8d} | {hist[-1].get("elapsed_s", 0.0):5.0f}s | '
            f'{max(h["ev_return"] for h in hist):8.1f} | {max(h["ev_lift_pct"] for h in hist):8.1f}% | '
            f'{min(h["ev_pos_err_cm"] for h in hist):6.1f}cm | {max(h["ev_success_pct"] for h in hist):10.1f}%'
        )

    labels = list(runs.keys())
    fast_lbl, base_lbl = labels[0], labels[-1]
    fast_h, base_h = runs[fast_lbl], runs[base_lbl]
    base_final_ret, base_final_pos = base_h[-1]['ev_return'], base_h[-1]['ev_pos_err_cm']

    print(f'\nspeedup: {fast_lbl!r} vs {base_lbl!r}')
    for desc, key, thresh, mini in (
        (f'return >= {base_final_ret:.1f} (baseline final)', 'ev_return', base_final_ret, False),
        ('unseen lift >= 10%', 'ev_lift_pct', 10.0, False),
        (f'3d pos err <= {base_final_pos:.1f}cm (baseline final)', 'ev_pos_err_cm', base_final_pos, True),
    ):
        cf = _first_crossing(fast_h, key, thresh, minimize = mini)
        cb = _first_crossing(base_h, key, thresh, minimize = mini)
        if cf and cb and cf[0] > 0 and cf[1] > 0:
            print(
                f'  {desc:44s}: {cb[0] / cf[0]:5.1f}x steps ({cf[0]:,} vs {cb[0]:,}) | '
                f'{cb[1] / cf[1]:4.2f}x wall-clock ({cf[1]:.0f}s vs {cb[1]:.0f}s)'
            )


if __name__ == '__main__':
    fire.Fire(compare)
