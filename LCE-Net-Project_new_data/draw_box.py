"""Rough disease box for one potato leaf photo, using occlusion.

Run from the repo root:  python src/draw_box.py path/to/leaf.jpg
The classifier was never trained to locate anything, so treat the box as a hint.
"""
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    load = torch.jit.load
except AttributeError:
    from torch.jit._serialization import load

CLASSES = ['Early blight', 'Late blight', 'Healthy']
SIZE, PATCH, STEP = 224, 48, 16

model = load('checkpoints/lcenet_pruned_b.pt', map_location='cpu').eval()
img = Image.open(sys.argv[1]).convert('RGB').resize((SIZE, SIZE))
x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
x = (x - 0.5) / 0.5

with torch.no_grad():
    logits = model(x[None])[0]
    probs = logits.softmax(0)
    cls = int(probs.argmax())

    def score(z):
        # raw score of the chosen class against the others (probabilities saturate at 100%)
        return float(z[cls] - (z.sum() - z[cls]) / (len(z) - 1))

    base = score(logits)
    heat, count = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    # hide one square at a time and see how much the confidence drops
    for top in range(0, SIZE - PATCH + 1, STEP):
        for left in range(0, SIZE - PATCH + 1, STEP):
            hidden = x.clone()
            hidden[:, top:top + PATCH, left:left + PATCH] = 0
            drop = base - score(model(hidden[None])[0])
            heat[top:top + PATCH, left:left + PATCH] += max(drop, 0)
            count[top:top + PATCH, left:left + PATCH] += 1
heat /= np.maximum(count, 1)

label = f'{CLASSES[cls]} {probs[cls].item():.0%}'
out = img.copy()
draw = ImageDraw.Draw(out)
if CLASSES[cls] != 'Healthy' and heat.max() > 0:
    ys, xs = np.where(heat >= 0.5 * heat.max())
    draw.rectangle([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], outline='red', width=3)
else:
    label += ' (no box)'
draw.text((5, 5), label, fill='yellow')
out.resize((448, 448)).save('box_result.png')
print(label, '-> box_result.png')
