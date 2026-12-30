# Pruning LCE-Net for leaf disease classification

I wanted to see how small LCE-Net (EfficientNet-B0 with a light CBAM block) can get before it stops being useful. The model is trained on leaf images from 7 classes, then structurally pruned from about 4M parameters to under 90k using [Torch-Pruning](https://github.com/VainF/Torch-Pruning), with the full model as a distillation teacher.

The original LCE-Net code is from [moufamiao/LCE-Net](https://github.com/moufamiao/LCE-Net).

## Where it stands

| Model | Params | Val | Test |
|---|---|---|---|
| Unpruned teacher | 4,029,413 | 84.0% | 83.5% |
| Final pruned (activation, then HRank, then LAMP) | 89,565 | 58.7% | 56.5% |
| Same, with horizontal-flip TTA | 89,565 | n/a | 61.3% |

So the model got about 45x smaller, but lost around 27 points of test accuracy. It's not good enough to deploy at this size.

I compared five criteria on their own (magnitude, HRank, activation, LAMP, Taylor), then every ordering of the best three, plus an ensemble of them. LAMP was the strongest single criterion (57.4% test). All runs are in `prune_results/results.json`.

![results](docs/pruning_results_chart.png)

In the chart, only the last pair of bars uses the longer fine-tune and TTA, so don't compare it directly with the others.

## Layout

```
src/             training, pruning and plotting scripts
legacy/          earlier versions, kept for reference
data/            leaf_diseases (7 classes) and potato (3 classes, older experiments)
checkpoints/     trained weights
prune_results/   pruned models and results.json
docs/            report, plots and the log of the full run
```

## Running it

Run everything from the repo root.

```bash
pip install -r requirements.txt

# train the teacher
python src/final_lcenet_new.py --oversample --out checkpoints/best_model_final_new.pth

# pruning study
python src/prune_pipeline.py --budget 90000
```

The pipeline skips runs already listed in `prune_results/results.json`. Pass `--out_dir` with a new folder to start fresh, and be aware that retraining the teacher makes the saved results stale.

## Known problems

- `data/leaf_diseases` has some duplicate images. 17 of the 462 test images also appear in training, and 6 images are filed under two classes, so test numbers are slightly optimistic.
- `data/potato` has every image twice. About half of its validation and test images are also in training, so don't trust accuracy measured on it.
- Pest is the weakest class (28 of 105 correct after pruning).
- Each configuration was run with one seed.
