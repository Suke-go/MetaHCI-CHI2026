"""Mixed-Effects Logistic Regression for Ripeness Effect Size.

Model: Hit ~ Ripeness + (1 | Year)
- Fixed effect: Ripeness (continuous)
- Random effect: Year (random intercept)

Output: Odds ratio, CI, and variance components
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Try to import statsmodels
try:
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.formula.api import mixedlm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("statsmodels not installed. Installing...")
    import subprocess
    subprocess.run(["pip", "install", "statsmodels"], check=True)
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.formula.api import mixedlm

# Load data
bootstrap_dir = Path("results/bootstrap_v2")
bootstrap_data = {}

for f in sorted(bootstrap_dir.glob("bootstrap_stability_*.json")):
    year = int(f.stem.split("_")[-1])
    with open(f, "r", encoding="utf-8") as fp:
        bootstrap_data[year] = json.load(fp)

with open("results/rq2/rq2_verification.json", "r", encoding="utf-8") as f:
    rq2_data = json.load(f)

# Build hit lookup
hit_lookup = {}
for r in rq2_data["results"]:
    if "error" in r:
        continue
    key = (r["year"], r["topic"])
    hit_lookup[key] = {
        "hit": 1 if r.get("hit", False) else 0,
        "passed_gate": r.get("passed_gate", False),
    }

# Build DataFrame
rows = []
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
        
        jaccard = curr.get("gap_stability", {}).get("mean_jaccard", 0)
        h1_t = curr.get("h1_complexity", {}).get("mean", 0)
        h1_t1 = prev.get("h1_complexity", {}).get("mean", 0)
        
        delta_h1 = h1_t - h1_t1
        ripeness = -delta_h1  # Negative change = closing
        
        key = (year, topic)
        hit_info = hit_lookup.get(key, {})
        hit = hit_info.get("hit", 0)
        passed_gate = hit_info.get("passed_gate", False)
        
        if passed_gate:
            rows.append({
                "year": year,
                "topic": topic,
                "jaccard": jaccard,
                "ripeness": ripeness,
                "hit": hit,
            })

df = pd.DataFrame(rows)
print(f"Dataset: {len(df)} observations across {df['year'].nunique()} years")
print(f"Hits: {df['hit'].sum()} ({df['hit'].mean()*100:.1f}%)")

# Standardize predictors for interpretability
df["ripeness_z"] = (df["ripeness"] - df["ripeness"].mean()) / df["ripeness"].std()
df["jaccard_z"] = (df["jaccard"] - df["jaccard"].mean()) / df["jaccard"].std()

print("\n" + "="*70)
print("MIXED-EFFECTS LOGISTIC REGRESSION")
print("Model: Hit ~ Ripeness_z + (1 | Year)")
print("="*70)

# Note: statsmodels has limited support for GLMM
# We'll use a linear approximation (LPM with random effects) which is common for binary outcomes
# For true logistic GLMM, we'd need lme4 in R or pymc

# Linear Probability Model with Random Effects
model = mixedlm("hit ~ ripeness_z", df, groups=df["year"])
result = model.fit(method="powell")

print("\n" + str(result.summary()))

# Extract key results
fe = result.fe_params
fe_se = np.sqrt(np.diag(result.cov_params()))

print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

ripeness_coef = fe["ripeness_z"]
ripeness_se = fe_se[1]  # Second coefficient (after intercept)
ripeness_ci_low = ripeness_coef - 1.96 * ripeness_se
ripeness_ci_high = ripeness_coef + 1.96 * ripeness_se

print(f"\nRipeness Effect (Linear Probability Model):")
print(f"  Coefficient: {ripeness_coef:.4f}")
print(f"  95% CI: [{ripeness_ci_low:.4f}, {ripeness_ci_high:.4f}]")
print(f"  p-value: {result.pvalues['ripeness_z']:.4f}")

if ripeness_ci_low > 0:
    print(f"\n  -> Ripeness has a SIGNIFICANT positive effect on Hit probability")
elif ripeness_ci_high < 0:
    print(f"\n  -> Ripeness has a SIGNIFICANT negative effect on Hit probability")
else:
    print(f"\n  -> Effect is NOT statistically significant (CI includes 0)")

print(f"\n  Interpretation: 1 SD increase in Ripeness is associated with")
print(f"                  {ripeness_coef*100:+.1f} percentage point change in Hit probability")

# Year random effect variance
re_var = result.cov_re.iloc[0, 0]
print(f"\nYear-level variance (random intercept): {re_var:.6f}")

# ICC (Intraclass Correlation Coefficient)
# Proportion of variance explained by year
residual_var = result.scale
icc = re_var / (re_var + residual_var)
print(f"ICC (year-level clustering): {icc:.3f}")
print(f"  -> {icc*100:.1f}% of variance in Hit is due to year-level differences")

# Also run simple logistic regression for comparison
print("\n" + "="*70)
print("COMPARISON: Simple Logistic Regression (no random effects)")
print("="*70)

import statsmodels.api as sm
X = sm.add_constant(df["ripeness_z"])
logit_model = sm.Logit(df["hit"], X)
logit_result = logit_model.fit(disp=0)

print(logit_result.summary2())

# Odds ratio
or_ripe = np.exp(logit_result.params["ripeness_z"])
or_ci = np.exp(logit_result.conf_int().loc["ripeness_z"])
print(f"\nOdds Ratio for Ripeness (1 SD increase):")
print(f"  OR: {or_ripe:.3f}")
print(f"  95% CI: [{or_ci[0]:.3f}, {or_ci[1]:.3f}]")

if or_ci[0] > 1:
    print(f"  -> Ripeness SIGNIFICANTLY increases odds of Hit")
elif or_ci[1] < 1:
    print(f"  -> Ripeness SIGNIFICANTLY decreases odds of Hit")
else:
    print(f"  -> Effect is NOT statistically significant")

print("\nDone!")
