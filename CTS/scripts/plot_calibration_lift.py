"""Calibration Curve + Lift Analysis for RQ2 Verification.

Creates:
1. Rank → Hit Rate curve (sorted by Gap Score)
2. Lift vs Random baseline comparison
3. Precision@K table
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Load results
results_file = Path("results/rq2/rq2_verification.json")
with open(results_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# Extract valid samples (gated only)
samples = []
for r in data["results"]:
    if "error" in r:
        continue
    if not r.get("passed_gate", False):
        continue
    
    # Gap Score: use jaccard stability as primary score
    # Higher jaccard = more stable gap = more reliable signal
    gap_score = r.get("jaccard_score", 0)
    
    # Hit: did integration occur?
    hit = 1 if r.get("hit", False) else 0
    
    samples.append({
        "year": r["year"],
        "topic": r["topic"],
        "gap_score": gap_score,
        "es_dist": r["delta_dist"]["effect_size"],
        "hit": hit,
    })

print(f"Total gated samples: {len(samples)}")
print(f"Total hits: {sum(s['hit'] for s in samples)}")
print(f"Overall hit rate: {sum(s['hit'] for s in samples) / len(samples):.1%}")

# Sort by gap_score descending (higher = more confident gap)
samples_sorted = sorted(samples, key=lambda x: x["gap_score"], reverse=True)

# Calculate cumulative hit rate at each K
ks = list(range(1, len(samples_sorted) + 1))
cumulative_hits = np.cumsum([s["hit"] for s in samples_sorted])
hit_rates = cumulative_hits / np.array(ks)

# Random baseline (expected hit rate)
overall_hit_rate = sum(s["hit"] for s in samples) / len(samples)

# Lift = observed hit rate / expected hit rate
lifts = hit_rates / overall_hit_rate

# --- Plot 1: Calibration Curve ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax1 = axes[0]
ax1.plot(ks, hit_rates, 'b-', linewidth=2, label='TDA Gap (Ours)')
ax1.axhline(y=overall_hit_rate, color='r', linestyle='--', linewidth=1.5, label=f'Random ({overall_hit_rate:.1%})')
ax1.fill_between(ks, overall_hit_rate, hit_rates, 
                  where=(hit_rates > overall_hit_rate), 
                  alpha=0.3, color='green', label='Lift Region')
ax1.set_xlabel('Top K Gaps (ranked by Gap Score)', fontsize=12)
ax1.set_ylabel('Cumulative Hit Rate (Integration by t+3)', fontsize=12)
ax1.set_title('Calibration Curve: Gap Rank → Integration Probability', fontsize=14)
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(1, len(samples))
ax1.set_ylim(0, 1)

# --- Plot 2: Lift Curve ---
ax2 = axes[1]
ax2.plot(ks, lifts, 'g-', linewidth=2, label='Lift (vs Random)')
ax2.axhline(y=1.0, color='r', linestyle='--', linewidth=1.5, label='Baseline (Lift=1)')
ax2.set_xlabel('Top K Gaps (ranked by Gap Score)', fontsize=12)
ax2.set_ylabel('Lift (Observed / Expected Hit Rate)', fontsize=12)
ax2.set_title('Lift Curve: How Much Better Than Random?', fontsize=14)
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(1, len(samples))

plt.tight_layout()
plt.savefig('results/rq2/calibration_lift_curve.png', dpi=150, bbox_inches='tight')
print("\nSaved: results/rq2/calibration_lift_curve.png")

# --- Precision@K Table ---
print("\n" + "="*50)
print("PRECISION @ K")
print("="*50)
print(f"{'K':<8} {'Hits':<8} {'Precision':<12} {'Lift':<8}")
print("-"*40)

for k in [5, 10, 20, 30, 50, len(samples)]:
    if k > len(samples):
        continue
    hits_at_k = sum(s["hit"] for s in samples_sorted[:k])
    precision = hits_at_k / k
    lift = precision / overall_hit_rate
    print(f"{k:<8} {hits_at_k:<8} {precision:<12.1%} {lift:<8.2f}x")

# --- Top K Details ---
print("\n" + "="*50)
print("TOP 20 GAPS (by Gap Score)")
print("="*50)
print(f"{'Rank':<6} {'Year':<6} {'Topic':<15} {'Score':<8} {'ES':<8} {'Hit'}")
print("-"*55)
for i, s in enumerate(samples_sorted[:20], 1):
    hit_mark = "Y" if s["hit"] else ""
    print(f"{i:<6} {s['year']:<6} {s['topic']:<15} {s['gap_score']:.3f}    {s['es_dist']:+.2f}    {hit_mark}")

plt.show()
