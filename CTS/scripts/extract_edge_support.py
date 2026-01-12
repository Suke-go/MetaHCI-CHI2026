"""
Bootstrap Edge Support Extractor
=================================
Runs Bootstrap analysis and extracts edge-level support for prediction validation.
Stores results in a format usable for CHI Extended Abstract.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from collections import defaultdict
import numpy as np

# Check what data we have available
RESULTS_DIR = Path("results")
BOOTSTRAP_DIR = RESULTS_DIR / "bootstrap_fast"


def analyze_available_data():
    """Analyze what data files are available and their structure."""
    print("="*70)
    print("ANALYZING AVAILABLE DATA FOR PREDICTION VALIDATION")
    print("="*70)
    
    years_available = []
    
    # Check bootstrap_fast directory
    if BOOTSTRAP_DIR.exists():
        files = list(BOOTSTRAP_DIR.glob("bootstrap_stability_*.json"))
        years_available = sorted([int(f.stem.split("_")[-1]) for f in files])
        print(f"\nBootstrap stability files found: {len(files)}")
        print(f"Years: {min(years_available)}-{max(years_available)}")
    
    # Sample one file to understand structure
    if years_available:
        sample_file = BOOTSTRAP_DIR / f"bootstrap_stability_{years_available[-1]}.json"
        with open(sample_file, 'r') as f:
            data = json.load(f)
        
        print(f"\nSample file structure ({sample_file.name}):")
        print(f"  Top-level keys: {list(data.keys())[:5]}...")
        
        # Check if it's cluster-based
        first_key = list(data.keys())[0]
        if isinstance(data[first_key], dict):
            print(f"  {first_key} keys: {list(data[first_key].keys())}")
    
    return years_available


def extract_h1_complexity_trends(years):
    """
    Extract H1 complexity values per topic per year.
    This allows us to track topic-level trends.
    """
    print("\n" + "="*70)
    print("EXTRACTING H1 COMPLEXITY TRENDS")
    print("="*70)
    
    # topic -> year -> h1_complexity
    topic_trends = defaultdict(dict)
    
    target_years = [2015, 2018, 2020, 2022, 2024]
    
    for year in target_years:
        filepath = BOOTSTRAP_DIR / f"bootstrap_stability_{year}.json"
        if not filepath.exists():
            print(f"  {year}: File not found")
            continue
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for topic, info in data.items():
            if isinstance(info, dict) and 'h1_complexity' in info:
                h1_val = info['h1_complexity']
                # h1_complexity might be a dict with mean/std or a float
                if isinstance(h1_val, dict):
                    topic_trends[topic][year] = h1_val.get('mean', 0)
                else:
                    topic_trends[topic][year] = float(h1_val) if h1_val else 0
    
    # Print trends
    print(f"\n{'Cluster':<20} {'2015':>8} {'2018':>8} {'2020':>8} {'2022':>8} {'2024':>8} {'Trend':>10}")
    print("-"*80)
    
    results = []
    for topic in sorted(topic_trends.keys()):
        values = topic_trends[topic]
        row = f"{topic:<20}"
        vals = []
        for y in target_years:
            v = values.get(y, 0)
            if isinstance(v, dict):
                v = v.get('mean', 0)
            vals.append(float(v) if v else 0)
            row += f" {vals[-1]:>8.3f}"
        
        # Calculate trend
        if len(vals) >= 3:
            delta = vals[-1] - vals[0]
            if delta > 0.05:
                trend = "RISING"
            elif delta < -0.05:
                trend = "FALLING"
            else:
                trend = "STABLE"
        else:
            trend = "?"
        
        row += f" {trend:>10}"
        print(row)
        
        results.append({
            'topic': topic,
            'values': {str(y): v for y, v in zip(target_years, vals)},
            'trend': trend,
            'delta': vals[-1] - vals[0] if vals else 0
        })
    
    return results


def predict_and_validate(results):
    """
    Use 2020 data to predict 2024 trends and measure accuracy.
    """
    print("\n" + "="*70)
    print("PREDICTION VALIDATION (2020 -> 2024)")
    print("="*70)
    
    predictions = []
    
    for r in results:
        topic = r['topic']
        v2015 = r['values'].get('2015', 0)
        v2020 = r['values'].get('2020', 0)
        v2024 = r['values'].get('2024', 0)
        
        # Skip if missing data
        if v2020 == 0 and v2024 == 0:
            continue
        
        # Classify 2015->2020 trend
        delta_past = v2020 - v2015
        if v2015 == 0 and v2020 > 0:
            past_trend = 'NEW'
        elif delta_past > 0.03:
            past_trend = 'RISING'
        elif delta_past < -0.03:
            past_trend = 'FALLING'
        else:
            past_trend = 'STABLE'
        
        # Predict 2024
        if past_trend == 'RISING':
            prediction = 'WILL_RISE'
        elif past_trend == 'FALLING':
            prediction = 'WILL_FALL'
        elif past_trend == 'NEW' and v2020 > 0.05:
            prediction = 'WILL_GROW'
        else:
            prediction = 'WILL_STAY'
        
        # Actual 2020->2024
        delta_actual = v2024 - v2020
        if delta_actual > 0.03:
            actual = 'ROSE'
        elif delta_actual < -0.03:
            actual = 'FELL'
        else:
            actual = 'STAYED'
        
        # Check correctness
        correct = (
            (prediction == 'WILL_RISE' and actual == 'ROSE') or
            (prediction == 'WILL_FALL' and actual == 'FELL') or
            (prediction == 'WILL_STAY' and actual == 'STAYED') or
            (prediction == 'WILL_GROW' and actual in ['ROSE', 'STAYED'])
        )
        
        predictions.append({
            'topic': topic,
            'v2020': v2020,
            'v2024': v2024,
            'past_trend': past_trend,
            'prediction': prediction,
            'actual': actual,
            'correct': correct
        })
    
    # Summary
    correct_count = sum(1 for p in predictions if p['correct'])
    total = len(predictions)
    accuracy = correct_count / total * 100 if total > 0 else 0
    
    print(f"\n{'Topic':<20} {'2020':>8} {'2024':>8} {'Past':>8} {'Predict':>12} {'Actual':>8} {'Result':>8}")
    print("-"*80)
    
    for p in predictions:
        result = 'OK' if p['correct'] else 'NG'
        print(f"{p['topic']:<20} {p['v2020']:>8.3f} {p['v2024']:>8.3f} {p['past_trend']:>8} {p['prediction']:>12} {p['actual']:>8} {result:>8}")
    
    print("\n" + "="*70)
    print(f"PREDICTION ACCURACY: {correct_count}/{total} = {accuracy:.1f}%")
    print("="*70)
    
    # Save results
    output = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total': total,
        'predictions': predictions
    }
    
    output_path = RESULTS_DIR / "prediction_validation_topics.json"
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    return output


def main():
    years = analyze_available_data()
    
    if not years:
        print("ERROR: No bootstrap data found")
        return
    
    results = extract_h1_complexity_trends(years)
    validation = predict_and_validate(results)
    
    # Print summary for CHI paper
    print("\n" + "="*70)
    print("FOR CHI EXTENDED ABSTRACT:")
    print("="*70)
    print(f"""
Prediction Accuracy: {validation['accuracy']:.1f}%
- {validation['correct_count']}/{validation['total']} topic-level predictions correct
- Using H1 complexity as proxy for topic structural importance
- Validation: 2015->2020 trend to predict 2024 outcome
""")


if __name__ == "__main__":
    main()
