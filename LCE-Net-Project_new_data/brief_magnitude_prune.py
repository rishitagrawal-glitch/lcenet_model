"""
brief_magnitude_prune.py  -  Magnitude structured pruning with Torch-Pruning, following the brief.

Brief steps used here:
  Step 1  pip install torch-pruning                       (done once in the environment)
  Step 2  MagnitudeImportance(p=2)  (weight-based metric)
  Step 3  MetaPruner (= BasePruner in this version) with example_inputs and the classifier protected
  Step 4  skipped: magnitude pruning needs no activation pass
  Step 5  pruner.step() physically removes channels; fine-tune; repeat until <= budget; torch.save

Not implemented: HRank / ActivationMinMaxImportance. The installed torch-pruning has no such class.

Usage:
  python brief_magnitude_prune.py --data ./dataset_extracted --ckpt best_model_final_new.pth --budget 90000
"""
import argparse, copy
import torch
import torch_pruning as tp
from final_lcenet_new import EfficientNet_CBAM
from strategy_a import make_loaders, evaluate, FullNet, finetune, n_params


def make_magnitude_pruner(model, ex, ratio):
    # Step 2 + 3 from the brief
    return tp.pruner.MetaPruner(
        model, ex,
        importance=tp.importance.MagnitudeImportance(p=2),
        pruning_ratio=ratio,
        ignored_layers=[model.classifier],   # protect the final classification layer
        round_to=None,
    )


def search_magnitude_ratio(model, ex, target, iters=12):
    """Smallest pruning ratio whose one-shot result has <= target params (bisection on a CPU copy)."""
    lo, hi = 0.0, 0.98
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = copy.deepcopy(model).cpu()
        make_magnitude_pruner(m, ex.cpu(), mid).step()
        lo, hi = (lo, mid) if n_params(m) <= target else (mid, hi)
    return hi


def main():
    ap = argparse.ArgumentParser(description='Brief-style magnitude pruning (Torch-Pruning / DepGraph)')
    ap.add_argument('--data', default='./dataset_extracted')
    ap.add_argument('--ckpt', default='best_model_final_new.pth')
    ap.add_argument('--split', choices=['group', 'repo'], default='group')
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--budget', type=int, default=90000)
    ap.add_argument('--step_ratio', type=float, default=0.2,
                    help='each round aims to cut this fraction of params (the brief uses 0.2)')
    ap.add_argument('--ft', type=int, default=3, help='fine-tune epochs after each pruning round')
    ap.add_argument('--ft_final', type=int, default=30, help='fine-tune epochs at the end')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max_rounds', type=int, default=30)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--out', default='brief_magnitude_pruned')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {dev}')
    torch.manual_seed(0)
    tr, va, te, classes = make_loaders(a.data, a.split, a.res, a.bs, workers=a.workers)
    ex = torch.randn(1, 3, a.res, a.res, device=dev)     # Step 3: example_inputs for DepGraph tracing

    # Teacher: the trained, unpruned model (also used for knowledge distillation)
    teacher = EfficientNet_CBAM(num_classes=len(classes), pretrained=False)
    teacher.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    teacher = teacher.to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f'teacher: params={n_params(teacher):,}  val={evaluate(teacher, va, dev):.4f}  test={evaluate(teacher, te, dev):.4f}')

    student = FullNet(teacher).to(dev)
    for p in student.parameters():
        p.requires_grad_(True)

    # Steps 2-5 repeated: prune a little, recover with fine-tuning, until the budget is reached
    rounds = 0
    while n_params(student) > a.budget and rounds < a.max_rounds:
        rounds += 1
        target = max(a.budget, int(n_params(student) * (1 - a.step_ratio)))
        ratio = search_magnitude_ratio(student, ex, target)
        make_magnitude_pruner(student, ex, ratio).step()
        print(f'round {rounds}: ratio {ratio:.3f} -> {n_params(student):,} params')
        finetune(student, teacher, tr, va, dev, a.ft, a.lr, f'mag{rounds}')

    assert n_params(student) <= a.budget, f'{n_params(student):,} params - budget missed'

    # Final fine-tune, keep the best validation checkpoint
    finetune(student, teacher, tr, va, dev, a.ft_final, a.lr, 'final', save_best=True)
    val_acc = evaluate(student, va, dev)
    test_acc = evaluate(student, te, dev)
    print(f'\nFINAL params={n_params(student):,}  val={val_acc:.4f}  TEST={test_acc:.4f}')

    student = student.cpu().eval()
    torch.save(student.state_dict(), a.out + '.pth')
    torch.save(student, a.out + '_module.pt')            # Step 5: save the module directly
    print(f'Saved {a.out}.pth (state_dict) and {a.out}_module.pt (full module)')


if __name__ == '__main__':
    main()
