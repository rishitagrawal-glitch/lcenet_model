import os
import json
import matplotlib.pyplot as plt
import numpy as np

# Load results
with open('prune_results/results.json') as f:
    data = json.load(f)

teacher_val = data['teacher']['val'] * 100
teacher_test = data['teacher']['test'] * 100

name_map = {
    'single:magnitude': 'Magnitude\n(Weight L2)',
    'single:taylor': 'Taylor\n(Gradient)',
    'single:hrank': 'HRank\n(Feature SVD)',
    'single:activation': 'Activation\n(Mean |A|)',
    'single:lamp': 'LAMP\n(Layer-Adaptive)',
    'seq:lamp>hrank>activation': 'Seq: LAMP>\nHRank>Act',
    'seq:activation>lamp>hrank': 'Seq: Act>\nLAMP>HRank',
    'seq:lamp>activation>hrank': 'Seq: LAMP>\nAct>HRank',
    'seq:hrank>activation>lamp': 'Seq: HRank>\nAct>LAMP',
    'seq:hrank>lamp>activation': 'Seq: HRank>\nLAMP>Act',
    'seq:activation>hrank>lamp': 'Seq: Act>\nHRank>LAMP',
    'ens:lamp+activation+hrank': 'Consensus\nEnsemble',
}

methods = []
val_scores = []
test_scores = []
params = []

# Sort all runs by validation accuracy
sorted_runs = sorted(data['runs'].items(), key=lambda kv: kv[1]['val'])

for key, r in sorted_runs:
    label = name_map.get(key, key)
    methods.append(label)
    val_scores.append(r['val'] * 100)
    test_scores.append(r['test'] * 100)
    params.append(r['params'])

# Add the final 40-epoch fine-tuned winner
if 'final' in data:
    f = data['final']
    methods.append(f"FINAL WINNER\n(40ep KD + TTA)")
    val_scores.append(f['val'] * 100)
    test_scores.append(f.get('test_tta', f['test']) * 100)
    params.append(f['params'])

# Set up figure
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
x = np.arange(len(methods))
width = 0.38

# Color scheme
c_val = '#2563EB'   # Vibrant Blue
c_test = '#059669'  # Emerald Green

bars1 = ax.bar(x - width/2, val_scores, width, label='Validation Accuracy', color=c_val, zorder=3)
bars2 = ax.bar(x + width/2, test_scores, width, label='Test Accuracy (Held-out)', color=c_test, zorder=3)

# Highlight final winner bars
bars1[-1].set_color('#7C3AED') # Purple
bars2[-1].set_color('#D97706') # Amber Gold

def autolabel(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#0F172A')

autolabel(bars1)
autolabel(bars2)

# Teacher baseline dashed lines
ax.axhline(teacher_val, color='#DC2626', linestyle='--', linewidth=1.5, zorder=2,
           label=f'Teacher Baseline Val ({teacher_val:.1f}%) [4,029,413 params]')
ax.axhline(teacher_test, color='#EA580C', linestyle=':', linewidth=1.5, zorder=2,
           label=f'Teacher Baseline Test ({teacher_test:.1f}%)')

# Styling
ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold', color='#0F172A')
ax.set_title('LCE-Net Structured Pruning: Complete Final Results Across All Methods\n(All pruned models: ~89.5k params | 97.8% Physical Parameter Reduction)',
             fontsize=13, fontweight='bold', pad=15, color='#0F172A')
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=8.5, fontweight='bold', color='#334155')
ax.set_ylim(0, 100)
ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
ax.set_axisbelow(True)

# Legend
ax.legend(loc='upper left', framealpha=0.95, facecolor='white', edgecolor='#CBD5E1', fontsize=9.5)

plt.tight_layout()
plt.subplots_adjust(bottom=0.14)

out_path = 'pruning_results_chart.png'
plt.savefig(out_path, dpi=300)
print(f'Final chart saved successfully to {out_path}')
