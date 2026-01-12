"""Robust Statistical Evidence for CHI Review.

Creates:
1. Year-by-year P@10 difference (Ripeness - Jaccard) with boxplot
2. Lift CI via year bootstrap
3. Ablation table (4 conditions)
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

# Load RQ2 verification results
with open("results/rq2/rq2_verification.json", "r", encoding="utf-8") as f:
    rq2_data = json.load(f)

# Build sample data with all features
samples_by_year = defaultdict(list)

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

years = sorted(bootstrap_data.keys())
topics = list(bootstrap_data[years[0]].keys())

for year in years:
    if year - 1 not in bootstrap_data:
        continue
    
    for topic in topics:
        if topic not in bootstrap_data[year] or topic not in bootstrap_data[year - 1]:
            continue
        
        curr = bootstrap_data[year][topic]
        prev = bootstrap_data[year - 1][topic]
        
        jaccard_t = curr.get("gap_stability", {}).get("mean_jaccard", 0)
        h1_t = curr.get("h1_complexity", {}).get("mean", 0)
        h1_t1 = prev.get("h1_complexity", {}).get("mean", 0)
        
        delta_h1 = h1_t - h1_t1
        ripeness = -delta_h1  # Negative change = closing
        
        key = (year, topic)
        hit_info = hit_lookup.get(key, {})
        hit = hit_info.get("hit", False)
        passed_gate = hit_info.get("passed_gate", False)
        
        if passed_gate:
            samples_by_year[year].append({
                "topic": topic,
                "jaccard": jaccard_t,
                "ripeness": ripeness,
                "hit": 1 if hit else 0,
            })

# ============================================================
# 1. YEAR-BY-YEAR P@K ANALYSIS
# ============================================================

def precision_at_k(samples, score_key, k):
    """Calculate Precision@K for a given scoring method."""
    if len(samples) < k:
        return None
    sorted_samples = sorted(samples, key=lambda x: x[score_key], reverse=True)
    hits_at_k = sum(s["hit"] for s in sorted_samples[:k])
    return hits_at_k / k

print("="*70)
print("YEAR-BY-YEAR P@K ANALYSIS")
print("="*70)

k_values = [5, 10]
year_results = []

print(f"\n{'Year':<8} {'N':<6} {'Hits':<6} {'P@5_Ripe':<10} {'P@5_Jacc':<10} {'P@10_Ripe':<10} {'P@10_Jacc':<10}")
print("-"*70)

for year in sorted(samples_by_year.keys()):
    samples = samples_by_year[year]
    n_samples = len(samples)
    n_hits = sum(s["hit"] for s in samples)
    
    if n_samples < 5:
        continue
    
    p5_ripe = precision_at_k(samples, "ripeness", 5)
    p5_jacc = precision_at_k(samples, "jaccard", 5)
    p10_ripe = precision_at_k(samples, "ripeness", 10) if n_samples >= 10 else None
    p10_jacc = precision_at_k(samples, "jaccard", 10) if n_samples >= 10 else None
    
    year_results.append({
        "year": year,
        "n": n_samples,
        "hits": n_hits,
        "p5_ripe": p5_ripe,
        "p5_jacc": p5_jacc,
        "p10_ripe": p10_ripe,
        "p10_jacc": p10_jacc,
        "diff_p5": (p5_ripe - p5_jacc) if p5_ripe and p5_jacc else None,
        "diff_p10": (p10_ripe - p10_jacc) if p10_ripe and p10_jacc else None,
    })
    
    p5r = f"{p5_ripe:.1%}" if p5_ripe else "N/A"
    p5j = f"{p5_jacc:.1%}" if p5_jacc else "N/A"
    p10r = f"{p10_ripe:.1%}" if p10_ripe else "N/A"
    p10j = f"{p10_jacc:.1%}" if p10_jacc else "N/A"
    
    print(f"{year:<8} {n_samples:<6} {n_hits:<6} {p5r:<10} {p5j:<10} {p10r:<10} {p10j:<10}")

# Calculate mean difference and CI
valid_diffs_p5 = [r["diff_p5"] for r in year_results if r["diff_p5"] is not None]
valid_diffs_p10 = [r["diff_p10"] for r in year_results if r["diff_p10"] is not None]

print("\n" + "="*70)
print("SUMMARY: Ripeness - Jaccard Difference")
print("="*70)

if valid_diffs_p5:
    mean_diff_p5 = np.mean(valid_diffs_p5)
    std_diff_p5 = np.std(valid_diffs_p5)
    n_p5 = len(valid_diffs_p5)
    ci_p5 = 1.96 * std_diff_p5 / np.sqrt(n_p5)
    print(f"P@5 Difference:  {mean_diff_p5:+.1%} (95% CI: [{mean_diff_p5-ci_p5:+.1%}, {mean_diff_p5+ci_p5:+.1%}], n={n_p5})")

if valid_diffs_p10:
    mean_diff_p10 = np.mean(valid_diffs_p10)
    std_diff_p10 = np.std(valid_diffs_p10)
    n_p10 = len(valid_diffs_p10)
    ci_p10 = 1.96 * std_diff_p10 / np.sqrt(n_p10)
    print(f"P@10 Difference: {mean_diff_p10:+.1%} (95% CI: [{mean_diff_p10-ci_p10:+.1%}, {mean_diff_p10+ci_p10:+.1%}], n={n_p10})")

# ============================================================
# 2. ABLATION TABLE
# ============================================================

print("\n" + "="*70)
print("ABLATION TABLE (Pooled across all years)")
print("="*70)

# Pool all gated samples
all_samples = []
for year, samples in samples_by_year.items():
    all_samples.extend(samples)

base_rate = sum(s["hit"] for s in all_samples) / len(all_samples)

conditions = [
    ("Jaccard Only", "jaccard"),
    ("Ripeness Only", "ripeness"),
    # Two-stage: Gate by Jaccard, Rank by Ripeness (already implicit in gated samples)
]

print(f"\nBase Rate: {base_rate:.1%} ({sum(s['hit'] for s in all_samples)}/{len(all_samples)} hits)")
print(f"\n{'Condition':<20} {'P@5':<10} {'Lift@5':<10} {'P@10':<10} {'Lift@10':<10}")
print("-"*60)

for name, score_key in conditions:
    sorted_samples = sorted(all_samples, key=lambda x: x[score_key], reverse=True)
    
    p5 = sum(s["hit"] for s in sorted_samples[:5]) / 5
    p10 = sum(s["hit"] for s in sorted_samples[:10]) / 10
    lift5 = p5 / base_rate
    lift10 = p10 / base_rate
    
    print(f"{name:<20} {p5:.1%}     {lift5:.2f}x      {p10:.1%}     {lift10:.2f}x")

# Random baseline
print(f"{'Random':<20} {base_rate:.1%}     1.00x      {base_rate:.1%}     1.00x")

# ============================================================
# 3. BOOTSTRAP CI FOR LIFT
# ============================================================

print("\n" + "="*70)
print("BOOTSTRAP CI FOR LIFT@10 (Year-level resampling)")
print("="*70)

n_bootstrap = 1000
np.random.seed(42)

lift_bootstrap_ripe = []
lift_bootstrap_jacc = []

year_list = list(samples_by_year.keys())

for _ in range(n_bootstrap):
    # Resample years with replacement
    sampled_years = np.random.choice(year_list, size=len(year_list), replace=True)
    
    # Collect samples from sampled years
    boot_samples = []
    for y in sampled_years:
        boot_samples.extend(samples_by_year[y])
    
    if len(boot_samples) < 10:
        continue
    
    boot_base = sum(s["hit"] for s in boot_samples) / len(boot_samples)
    if boot_base == 0:
        continue
    
    # Ripeness
    sorted_ripe = sorted(boot_samples, key=lambda x: x["ripeness"], reverse=True)
    p10_ripe = sum(s["hit"] for s in sorted_ripe[:10]) / 10
    lift_bootstrap_ripe.append(p10_ripe / boot_base)
    
    # Jaccard
    sorted_jacc = sorted(boot_samples, key=lambda x: x["jaccard"], reverse=True)
    p10_jacc = sum(s["hit"] for s in sorted_jacc[:10]) / 10
    lift_bootstrap_jacc.append(p10_jacc / boot_base)

lift_ripe_mean = np.mean(lift_bootstrap_ripe)
lift_ripe_ci = np.percentile(lift_bootstrap_ripe, [2.5, 97.5])

lift_jacc_mean = np.mean(lift_bootstrap_jacc)
lift_jacc_ci = np.percentile(lift_bootstrap_jacc, [2.5, 97.5])

print(f"Ripeness Lift@10: {lift_ripe_mean:.2f}x (95% CI: [{lift_ripe_ci[0]:.2f}, {lift_ripe_ci[1]:.2f}])")
print(f"Jaccard Lift@10:  {lift_jacc_mean:.2f}x (95% CI: [{lift_jacc_ci[0]:.2f}, {lift_jacc_ci[1]:.2f}])")

# ============================================================
# 4. PLOT: Boxplot of Year-by-Year Difference
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Boxplot of P@K differences
ax1 = axes[0]
data_to_plot = [
    [r["diff_p5"] for r in year_results if r["diff_p5"] is not None],
    [r["diff_p10"] for r in year_results if r["diff_p10"] is not None],
]
bp = ax1.boxplot(data_to_plot, labels=['P@5', 'P@10'], patch_artist=True)
ax1.axhline(y=0, color='r', linestyle='--', linewidth=1.5, label='No Difference')
ax1.set_ylabel('Precision Difference (Ripeness - Jaccard)', fontsize=11)
ax1.set_title('Year-by-Year P@K Improvement\n(Ripeness vs Jaccard)', fontsize=12)
ax1.grid(True, alpha=0.3)

# Bootstrap CI comparison
ax2 = axes[1]
positions = [1, 2]
means = [lift_ripe_mean, lift_jacc_mean]
cis_low = [lift_ripe_ci[0], lift_jacc_ci[0]]
cis_high = [lift_ripe_ci[1], lift_jacc_ci[1]]

ax2.bar(positions, means, color=['steelblue', 'seagreen'], alpha=0.7)
ax2.errorbar(positions, means, 
             yerr=[[m - l for m, l in zip(means, cis_low)],
                   [h - m for m, h in zip(means, cis_high)]],
             fmt='none', color='black', capsize=5)
ax2.axhline(y=1.0, color='r', linestyle='--', linewidth=1.5, label='Baseline (Lift=1)')
ax2.set_xticks(positions)
ax2.set_xticklabels(['Ripeness', 'Jaccard'])
ax2.set_ylabel('Lift@10', fontsize=11)
ax2.set_title('Lift@10 with 95% Bootstrap CI\n(Year-level resampling)', fontsize=12)
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/rq2/robust_statistics.png', dpi=150, bbox_inches='tight')
print("\nSaved: results/rq2/robust_statistics.png")

print("\nDone!")
