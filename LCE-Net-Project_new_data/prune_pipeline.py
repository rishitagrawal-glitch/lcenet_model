"""
prune_pipeline.py  -  Structured pruning study for LCE-Net with Torch-Pruning (DepGraph)

Part 1 (the brief): structured pruning that physically removes channels.
    Every technique builds a DepGraph pruner (tp.pruner.MetaPruner == BasePruner in this version) with
    example_inputs and the classifier protected, calls pruner.step() to shrink the tensors, then fine-tunes.
      magnitude   MagnitudeImportance(p=2)                              weight-based        (brief)
      hrank       mean matrix rank of each channel's feature map        activation-based    (brief: HRank)
      activation  mean |activation| of each channel's feature map       activation-based    (brief)
      lamp        LAMPImportance, global                                weight-based        (strategy_a.py)
      taylor      GroupTaylorImportance, first-order Taylor             gradient-based      (strategy_a.py)
      fpgm        FPGMImportance, geometric median                      weight-based        (optional)

Part 2: rank the techniques by VALIDATION accuracy after the same fine-tune, take the top 3, and try
    every way to combine them:
      seq:A>B>C   A does the first third of the reduction (log scale), then B, then C     (6 orders)
      ens:A+B+C   one criterion = average of the three rank-normalised scores            (1 run)
    The best run overall (by val) is fine-tuned longer. TEST is reported for every run but never used to choose.

All runs prune the same teacher to the same parameter budget with the same round schedule and the same
knowledge-distillation fine-tuning, so only the pruning criterion differs.
Results go to <out_dir>/results.json after every run; re-running the same command skips finished runs.

Usage:
  # smoke test: a few minutes, only checks that every code path runs
  python prune_pipeline.py --limit 64 --ft_round 0 --ft_rank 1 --ft_final 1 --stat_batches 1 --taylor_batches 1 --out_dir smoke_results
  # full study
  python prune_pipeline.py --data ./dataset_extracted --ckpt best_model_final_new.pth --budget 90000
"""
import argparse, itertools, json, math, os
from contextlib import contextmanager
import torch, torch.nn as nn
import torch_pruning as tp
from torch_pruning.pruner import function
from final_lcenet_new import EfficientNet_CBAM
from strategy_a import make_loaders, evaluate, FullNet, finetune, kd_loss, n_params, make_pruner, search_ratio


# ----------------------------------------------------------------------------- importance criteria
class FeatureMapImportance(tp.importance.GroupMagnitudeImportance):
    """Activation-based importance from the feature maps each layer receives (needs a few batches of data).
      stat='rank'      HRank: mean matrix rank of each channel's HxW feature map
      stat='mean_abs'  mean |activation| of each channel
    Statistics are averaged over all batches (tp.importance.ActivationImportance keeps only the last one).
    Linear layers and 1x1 maps have no spatial rank, so they use mean |activation|; inside a group, rank
    scores are used whenever any layer provides them, so the two scales are never mixed."""

    rank_images = 8                                       # images per batch used for the (costly) SVD rank

    def __init__(self, stat):
        super().__init__(p=1)
        self.stat = stat
        self.stats = {}                                   # module -> [sum, count, is_rank]

    @contextmanager
    def compute_importance(self, model):
        self.stats = {}

        @torch.no_grad()
        def hook(module, inputs, output):
            x = inputs[0].detach().float()
            if isinstance(module, nn.Linear):
                s, is_rank = x.abs().reshape(-1, x.shape[-1]).mean(0), False
            elif self.stat == 'rank' and x.shape[2] * x.shape[3] > 1:
                ranks = [torch.linalg.matrix_rank(xi).float() for xi in x[:self.rank_images]]
                s, is_rank = torch.stack(ranks).mean(0), True
            else:
                s, is_rank = x.abs().mean((0, 2, 3)), False
            if module in self.stats:
                self.stats[module][0] += s
                self.stats[module][1] += 1
            else:
                self.stats[module] = [s, 1, is_rank]

        hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    @torch.no_grad()
    def __call__(self, group):
        found = {True: ([], []), False: ([], [])}
        for i, (dep, idxs) in enumerate(group):
            if dep.pruning_fn not in (function.prune_conv_in_channels, function.prune_linear_in_channels):
                continue
            entry = self.stats.get(dep.layer)
            if entry is None:
                continue
            s, n, is_rank = entry
            found[is_rank][0].append((s / n)[idxs])
            found[is_rank][1].append(group[i].root_idxs)
        imps, root_idxs = found[True] if found[True][0] else found[False]
        if not imps:
            return None
        return self._normalize(self._reduce(imps, root_idxs), self.normalizer)


class EnsembleImportance(tp.importance.Importance):
    """Combine several criteria: each score vector becomes ranks in [0, 1], then the ranks are averaged."""

    def __init__(self, parts):
        self.parts = parts

    @torch.no_grad()
    def __call__(self, group):
        ranks = []
        for imp in self.parts:
            s = imp(group)
            if s is None:
                continue
            s = s.flatten().float()
            ranks.append(s.argsort().argsort().float() / max(1, s.numel() - 1))
        if not ranks:
            return None
        return torch.stack([r.to(ranks[0].device) for r in ranks]).mean(0)


# name -> (importance factory, global pruning?)
METHODS = {
    'magnitude':  (lambda: tp.importance.MagnitudeImportance(p=2), False),
    'hrank':      (lambda: FeatureMapImportance('rank'), False),
    'activation': (lambda: FeatureMapImportance('mean_abs'), False),
    'lamp':       (lambda: tp.importance.LAMPImportance(p=2), True),     # global, as in strategy_a.py
    'taylor':     (lambda: tp.importance.GroupTaylorImportance(), False),
    'fpgm':       (lambda: tp.importance.FPGMImportance(p=2), False),
}


# ----------------------------------------------------------------------------- pruning
def collect_data(student, teacher, tr, parts, dev, a):
    """Step 4 of the brief: Taylor needs gradients, HRank / activation need feature-map statistics."""
    if any(isinstance(p, tp.importance.GroupTaylorImportance) for p in parts):
        student.train()
        student.zero_grad()
        for b, (x, y) in enumerate(tr):
            if b >= a.taylor_batches:
                break
            x, y = x.to(dev), y.to(dev)
            with torch.no_grad():
                t = teacher(x)
            kd_loss(student(x), t, y).backward()
    for p in parts:
        if isinstance(p, FeatureMapImportance):
            student.eval()
            with p.compute_importance(student), torch.no_grad():
                for b, (x, _) in enumerate(tr):
                    if b >= a.stat_batches:
                        break
                    student(x.to(dev))


def prune_to(student, teacher, data, dev, ex, names, target, a, tag):
    """Repeat until <= target params: prune about step_ratio of the params with the criterion
    (one name, or several names = ensemble), then fine-tune briefly."""
    is_global = len(names) == 1 and METHODS[names[0]][1]
    rounds = 0
    while n_params(student) > target:
        rounds += 1
        if rounds > a.max_rounds:
            raise RuntimeError(f'{tag}: still {n_params(student):,} params after {a.max_rounds} rounds')
        goal = max(target, int(n_params(student) * (1 - a.step_ratio)))
        student.eval()                                    # keep BN statistics clean while the graph is traced
        if is_global:
            ratio = search_ratio(student, ex, goal, METHODS[names[0]][0], True, 0.9, iters=a.search_iters)
        elif goal * 0.9 > target:
            ratio = 1 - math.sqrt(1 - a.step_ratio)       # local pruning: params shrink roughly with width^2
        else:                                             # last local round: land exactly on the budget
            ratio = search_ratio(student, ex, goal, METHODS['magnitude'][0], False, iters=a.search_iters)
        parts = [METHODS[n][0]() for n in names]
        importance = parts[0] if len(parts) == 1 else EnsembleImportance(parts)
        pruner = make_pruner(student, ex, importance, ratio, 1, is_global, 0.9 if is_global else 1.0)
        collect_data(student, teacher, data['tr'], parts, dev, a)
        pruner.step()                                     # Step 5: tensors are physically resized here
        student.zero_grad(set_to_none=True)
        print(f'  [{tag}] round {rounds}: ratio {ratio:.3f} -> {n_params(student):,} params', flush=True)
        finetune(student, teacher, data['tr'], data['va'], dev, a.ft_round, a.lr_round, f'{tag} r{rounds}')


# ----------------------------------------------------------------------------- experiment bookkeeping
CONFIG_KEYS = ('ckpt', 'budget', 'split', 'res', 'step_ratio', 'ft_round', 'ft_rank', 'lr', 'lr_round', 'limit', 'seed')


def load_results(a):
    path = os.path.join(a.out_dir, 'results.json')
    config = {k: getattr(a, k) for k in CONFIG_KEYS}
    if not os.path.exists(path):
        return {'config': config, 'runs': {}}
    with open(path) as f:
        results = json.load(f)
    if results.get('config') != config:
        raise SystemExit(f'{path} was made with different settings:\n  {results.get("config")}\n'
                         f'  now: {config}\nUse a new --out_dir or delete that file.')
    return results


def save_results(a, results):
    with open(os.path.join(a.out_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)


def run_config(name, phases, teacher, data, dev, ex, a, results):
    """phases: list of (criterion names, param target). Prune, fine-tune, evaluate, save, record."""
    done = results['runs'].get(name)
    if done and os.path.exists(done['file']):
        print(f'[skip] {name}: already done (params={done["params"]:,} val={done["val"]:.4f})')
        return done
    print(f'\n=== {name} ===', flush=True)
    torch.manual_seed(a.seed)
    student = FullNet(teacher).to(dev)
    for p in student.parameters():
        p.requires_grad_(True)
    for names, target in phases:
        prune_to(student, teacher, data, dev, ex, names, target, a, name)
    finetune(student, teacher, data['tr'], data['va'], dev, a.ft_rank, a.lr, f'{name} ft', save_best=True)
    r = dict(params=n_params(student), val=evaluate(student, data['va'], dev),
             test=evaluate(student, data['te'], dev),
             file=os.path.join(a.out_dir, name.replace(':', '_').replace('>', '-').replace('+', '-') + '.pt'))
    torch.save(student.cpu(), r['file'])
    results['runs'][name] = r
    save_results(a, results)
    print(f'  -> {name}: params={r["params"]:,}  val={r["val"]:.4f}  test={r["test"]:.4f}', flush=True)
    return r


def print_table(results):
    print(f'\n{"run":<34}{"params":>10}{"val acc":>10}{"test acc":>10}')
    t = results.get('teacher')
    if t:
        print(f'{"teacher (unpruned)":<34}{t["params"]:>10,}{t["val"]:>10.4f}{t["test"]:>10.4f}')
    for name, r in sorted(results['runs'].items(), key=lambda kv: -kv[1]['val']):
        print(f'{name:<34}{r["params"]:>10,}{r["val"]:>10.4f}{r["test"]:>10.4f}')
    f = results.get('final')
    if f:
        print(f'{"FINAL (" + f["base"] + ")":<34}{f["params"]:>10,}{f["val"]:>10.4f}{f["test"]:>10.4f}'
              f'   test with flip-TTA: {f["test_tta"]:.4f}')


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Structured pruning study: single criteria -> top-3 combinations -> final fine-tune')
    ap.add_argument('--data', default='./dataset_extracted')
    ap.add_argument('--ckpt', default='best_model_final_new.pth')
    ap.add_argument('--split', choices=['group', 'repo'], default='group')
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--budget', type=int, default=90000, help='parameter budget for every pruned model')
    ap.add_argument('--methods', default='magnitude,hrank,activation,lamp,taylor',
                    help=f'comma list from: {", ".join(METHODS)}')
    ap.add_argument('--stage', choices=['singles', 'combos', 'all'], default='all',
                    help='singles = part 1 only; combos = parts 1+2; all = parts 1+2 + final fine-tune')
    ap.add_argument('--step_ratio', type=float, default=0.2, help='fraction of params removed per pruning round')
    ap.add_argument('--ft_round', type=int, default=1, help='KD epochs after each pruning round')
    ap.add_argument('--ft_rank', type=int, default=10, help='KD epochs after pruning, before ranking (same for every run)')
    ap.add_argument('--ft_final', type=int, default=40, help='extra KD epochs for the best run')
    ap.add_argument('--lr', type=float, default=3e-3, help='max LR of the ranking fine-tune')
    ap.add_argument('--lr_round', type=float, default=1e-3, help='max LR of the fine-tune between rounds')
    ap.add_argument('--lr_final', type=float, default=1e-3, help='max LR of the final fine-tune')
    ap.add_argument('--stat_batches', type=int, default=4, help='batches for HRank / activation statistics')
    ap.add_argument('--rank_images', type=int, default=8, help='images per batch used for the HRank SVD')
    ap.add_argument('--taylor_batches', type=int, default=8, help='batches for Taylor gradients')
    ap.add_argument('--search_iters', type=int, default=8, help='bisection steps when searching a pruning ratio')
    ap.add_argument('--max_rounds', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None, help='debug: use only N training images')
    ap.add_argument('--out_dir', default='prune_results')
    a = ap.parse_args()

    methods = [m.strip() for m in a.methods.split(',') if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit(f'unknown method(s): {unknown}; choose from {list(METHODS)}')
    FeatureMapImportance.rank_images = a.rank_images

    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev.type == 'cuda' else ''))
    tr, va, te, classes = make_loaders(a.data, a.split, a.res, a.bs, limit=a.limit, workers=a.workers)
    data = dict(tr=tr, va=va, te=te)
    ex = torch.randn(1, 3, a.res, a.res, device=dev)      # example_inputs for DepGraph tracing

    teacher = EfficientNet_CBAM(num_classes=len(classes), pretrained=False)
    teacher.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    teacher = teacher.to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    results = load_results(a)
    results['teacher'] = dict(params=n_params(teacher), val=evaluate(teacher, va, dev), test=evaluate(teacher, te, dev))
    save_results(a, results)
    print(f'teacher: params={results["teacher"]["params"]:,}  val={results["teacher"]["val"]:.4f}  '
          f'test={results["teacher"]["test"]:.4f}')

    # ---- Part 1: every technique alone, same budget and schedule
    singles = {m: run_config(f'single:{m}', [([m], a.budget)], teacher, data, dev, ex, a, results) for m in methods}
    top3 = sorted(methods, key=lambda m: (singles[m]['val'], -singles[m]['params']), reverse=True)[:3]
    print(f'\nTop 3 by validation accuracy: {top3}')

    # ---- Part 2: combine the top 3
    if a.stage in ('combos', 'all') and len(top3) == 3:
        q = (a.budget / n_params(teacher)) ** (1 / 3)
        targets = [int(n_params(teacher) * q), int(n_params(teacher) * q * q), a.budget]
        for order in itertools.permutations(top3):
            run_config('seq:' + '>'.join(order), [([m], t) for m, t in zip(order, targets)],
                       teacher, data, dev, ex, a, results)
        run_config('ens:' + '+'.join(top3), [(list(top3), a.budget)], teacher, data, dev, ex, a, results)

    # ---- Final: best run by validation, fine-tuned longer, tested once
    if a.stage == 'all':
        runs = results['runs']
        best = max(runs, key=lambda n: (runs[n]['val'], -runs[n]['params']))
        print(f'\n=== final fine-tune of the best run: {best} (val={runs[best]["val"]:.4f}) ===', flush=True)
        student = torch.load(runs[best]['file'], map_location='cpu', weights_only=False).to(dev)
        for p in student.parameters():
            p.requires_grad_(True)
        finetune(student, teacher, tr, va, dev, a.ft_final, a.lr_final, 'final', save_best=True)
        test_acc, yt, yp = evaluate(student, te, dev, return_preds=True)
        results['final'] = dict(base=best, params=n_params(student), val=evaluate(student, va, dev),
                                test=test_acc, test_tta=evaluate(student, te, dev, tta=True))
        save_results(a, results)

        from sklearn.metrics import classification_report, confusion_matrix
        print('\nFinal model - TEST classification report:')
        print(classification_report(yt, yp, labels=list(range(len(classes))), target_names=classes,
                                    digits=4, zero_division=0))
        cm = confusion_matrix(yt, yp, labels=list(range(len(classes))))
        print('Per-class accuracy:')
        for i, cls in enumerate(classes):
            total = cm[i].sum()
            print(f'  {cls:<15} {cm[i, i]}/{total} = ' + (f'{cm[i, i] / total:.4f}' if total else 'N/A'))

        student = student.cpu().eval()
        torch.save(student.state_dict(), os.path.join(a.out_dir, 'final_pruned.pth'))
        torch.save(student, os.path.join(a.out_dir, 'final_pruned_module.pt'))
        print(f'Saved {a.out_dir}/final_pruned.pth (state_dict) and {a.out_dir}/final_pruned_module.pt (full module)')

    print_table(results)


if __name__ == '__main__':
    main()
