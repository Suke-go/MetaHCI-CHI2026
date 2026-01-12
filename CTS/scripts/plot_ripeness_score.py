"""Ripeness Score Calculation (No Future Leak).

Two-stage ranking:
1. Gate: Jaccard >= threshold (reliable gaps only)
2. Rank: Ripeness Score (past-only features)

Ripeness Features (all computed from t-1 to t):
- ΔJaccard: change in gap stability (increasing = gap solidifying)
- ΔMeanDist: change in boundary word distance (negative = converging)
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Load all bootstrap results
bootstrap_dir = Path("results/bootstrap_v2")
bootstrap_data = {}

for f in sorted(bootstrap_dir.glob("bootstrap_stability_*.json")):
    year = int(f.stem.split("_")[-1])
    with open(f, "r", encoding="utf-8") as fp:
        bootstrap_data[year] = json.load(fp)

print(f"Loaded bootstrap data for years: {sorted(bootstrap_data.keys())}")

# Load RQ2 verification results (for Hit labels)
with open("results/rq2/rq2_verification.json", "r", encoding="utf-8") as f:
    rq2_data = json.load(f)

# Build lookup for Hit labels
hit_lookup = {}
for r in rq2_data["results"]:
    if "error" in r:
        continue
    key = (r["year"], r["topic"])
    hit_lookup[key] = {
        "hit": r.get("hit", False),
        "es_dist": r["delta_dist"]["effect_size"],
        "passed_gate": r.get("passed_gate", False),
    }

# Calculate Ripeness features for each (year, topic)
samples = []

years = sorted(bootstrap_data.keys())
topics = list(bootstrap_data[years[0]].keys())

for year in years:
    if year - 1 not in bootstrap_data:
        continue  # Need t-1 for delta
    
    for topic in topics:
        if topic not in bootstrap_data[year]:
            continue
        if topic not in bootstrap_data[year - 1]:
            continue
        
        # Current year data
        curr = bootstrap_data[year][topic]
        prev = bootstrap_data[year - 1][topic]
        
        jaccard_t = curr.get("gap_stability", {}).get("mean_jaccard", 0)
        jaccard_t1 = prev.get("gap_stability", {}).get("mean_jaccard", 0)
        
        h1_t = curr.get("h1_complexity", {}).get("mean", 0)
        h1_t1 = prev.get("h1_complexity", {}).get("mean", 0)
        
        # Delta features (past only)
        delta_jaccard = jaccard_t - jaccard_t1  # Positive = gap stabilizing
        delta_h1 = h1_t - h1_t1  # Positive = complexity increasing
        
        # Get Hit label (if available)
        key = (year, topic)
        hit_info = hit_lookup.get(key, {})
        hit = hit_info.get("hit", False)
        passed_gate = hit_info.get("passed_gate", False)
        es_dist = hit_info.get("es_dist", 0)
        
        # Ripeness Score: combination of past features
        # Hypothesis: gaps that are STABLE (high jaccard) AND SHRINKING (negative delta_h1)
        # are more likely to close
        # 
        # Alternative: gaps with INCREASING stability (positive delta_jaccard)
        # AND decreasing complexity (negative delta_h1) are closing
        
        # Simple composite (equal weight for now)
        # Higher score = more likely to close
        ripeness = -delta_h1  # Negative h1 change = gap shrinking
        
        samples.append({
            "year": year,
            "topic": topic,
            "jaccard": jaccard_t,
            "delta_jaccard": delta_jaccard,
            "h1": h1_t,
            "delta_h1": delta_h1,
            "ripeness": ripeness,
            "hit": 1 if hit else 0,
            "passed_gate": passed_gate,
            "es_dist": es_dist,
        })

print(f"\nTotal samples with delta features: {len(samples)}")
print(f"Samples with Hit labels: {len([s for s in samples if s['hit']])}")

# Filter to gated samples only (for fair comparison)
gated_samples = [s for s in samples if s["passed_gate"]]
print(f"Gated samples: {len(gated_samples)}")

# Sort by Ripeness Score (descending = higher ripeness first)
sorted_by_ripeness = sorted(gated_samples, key=lambda x: x["ripeness"], reverse=True)

# Calculate Precision@K and Lift
def calc_metrics(sorted_samples):
    ks = list(range(1, len(sorted_samples) + 1))
    cumulative_hits = np.cumsum([s["hit"] for s in sorted_samples])
    hit_rates = cumulative_hits / np.array(ks)
    overall_hit_rate = sum(s["hit"] for s in sorted_samples) / len(sorted_samples)
    lifts = hit_rates / overall_hit_rate if overall_hit_rate > 0 else hit_rates
    return ks, hit_rates, lifts, overall_hit_rate

# Compare: Ripeness vs Jaccard-only
sorted_by_jaccard = sorted(gated_samples, key=lambda x: x["jaccard"], reverse=True)

ks_ripe, hr_ripe, lift_ripe, base_rate = calc_metrics(sorted_by_ripeness)
ks_jacc, hr_jacc, lift_jacc, _ = calc_metrics(sorted_by_jaccard)

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax1 = axes[0]
ax1.plot(ks_ripe, hr_ripe, 'b-', linewidth=2, label='Ripeness Score')
ax1.plot(ks_jacc, hr_jacc, 'g--', linewidth=2, label='Jaccard Only')
ax1.axhline(y=base_rate, color='r', linestyle=':', linewidth=1.5, label=f'Random ({base_rate:.1%})')
ax1.set_xlabel('Top K Gaps', fontsize=12)
ax1.set_ylabel('Cumulative Hit Rate', fontsize=12)
ax1.set_title('Calibration: Ripeness vs Jaccard', fontsize=14)
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(1, len(gated_samples))
ax1.set_ylim(0, 1)

ax2 = axes[1]
ax2.plot(ks_ripe, lift_ripe, 'b-', linewidth=2, label='Ripeness Score')
ax2.plot(ks_jacc, lift_jacc, 'g--', linewidth=2, label='Jaccard Only')
ax2.axhline(y=1.0, color='r', linestyle=':', linewidth=1.5, label='Baseline (Lift=1)')
ax2.set_xlabel('Top K Gaps', fontsize=12)
ax2.set_ylabel('Lift', fontsize=12)
ax2.set_title('Lift Curve: Ripeness vs Jaccard', fontsize=14)
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(1, len(gated_samples))

plt.tight_layout()
plt.savefig('results/rq2/ripeness_calibration.png', dpi=150, bbox_inches='tight')
print("\nSaved: results/rq2/ripeness_calibration.png")

# Precision@K Table
print("\n" + "="*60)
print("PRECISION @ K COMPARISON")
print("="*60)
print(f"{'K':<8} {'Ripe Hits':<12} {'Ripe P@K':<12} {'Jacc Hits':<12} {'Jacc P@K'}")
print("-"*55)

for k in [5, 10, 20, 30, 50]:
    if k > len(gated_samples):
        continue
    ripe_hits = sum(s["hit"] for s in sorted_by_ripeness[:k])
    jacc_hits = sum(s["hit"] for s in sorted_by_jaccard[:k])
    ripe_p = ripe_hits / k
    jacc_p = jacc_hits / k
    print(f"{k:<8} {ripe_hits:<12} {ripe_p:<12.1%} {jacc_hits:<12} {jacc_p:.1%}")

# Top 10 by Ripeness
print("\n" + "="*60)
print("TOP 10 by RIPENESS SCORE")
print("="*60)
print(f"{'Rank':<6} {'Year':<6} {'Topic':<15} {'Ripeness':<10} {'Jaccard':<10} {'Hit'}")
print("-"*60)
for i, s in enumerate(sorted_by_ripeness[:10], 1):
    hit_mark = "Y" if s["hit"] else ""
    print(f"{i:<6} {s['year']:<6} {s['topic']:<15} {s['ripeness']:+.4f}    {s['jaccard']:.3f}      {hit_mark}")

# plt.show()  # Removed for headless execution
print("\nDone!")
