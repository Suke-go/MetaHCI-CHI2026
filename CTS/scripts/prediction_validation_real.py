"""
Prediction Validation with Real Data
=====================================
Uses actual Bootstrap stability results to validate trend predictions.
No simulated data - all values come from computed results.
"""

import json
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("results/bootstrap_fast")

def load_stability_data(years):
    """
    Load stability data for specified years from actual results files.
    """
    data = {}
    for year in years:
        filepath = RESULTS_DIR / f"bootstrap_stability_{year}.json"
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                data[year] = json.load(f)
        else:
            print(f"Warning: {filepath} not found")
            data[year] = {}
    return data


def extract_edge_stability(year_data):
    """
    Extract edge -> stability mapping from year data.
    Expected format varies, so we handle multiple formats.
    """
    edge_stability = {}
    
    if isinstance(year_data, dict):
        # Format 1: {"edges": [{"edge": "a-b", "support": 0.5}, ...]}
        if "edges" in year_data:
            for edge_info in year_data["edges"]:
                if isinstance(edge_info, dict):
                    edge = edge_info.get("edge", "")
                    support = edge_info.get("support", 0)
                    edge_stability[edge] = support
        
        # Format 2: {"edge_support": {"a-b": 0.5, ...}}
        elif "edge_support" in year_data:
            edge_stability = year_data["edge_support"]
        
        # Format 3: Direct edge -> support mapping
        elif all(isinstance(v, (int, float)) for v in year_data.values()):
            edge_stability = year_data
        
        # Format 4: {"stable_edges": [...], "all_edges": {...}}
        elif "all_edges" in year_data:
            edge_stability = year_data["all_edges"]
    
    return edge_stability


def classify_trend(s_past, s_current):
    """
    Classify trend based on past -> current change.
    """
    if s_past == 0 and s_current > 0:
        return 'new'
    
    delta = s_current - s_past
    
    if delta > 0.08:
        return 'rising'
    elif delta < -0.08:
        return 'declining'
    else:
        return 'stable'


def predict_future(trend, s_current):
    """
    Simple prediction rule.
    """
    if trend == 'rising' and s_current > 0.15:
        return 'will_rise'
    elif trend == 'declining':
        return 'will_decline'
    elif trend == 'stable':
        return 'will_stay_stable'
    elif trend == 'new' and s_current > 0.15:
        return 'will_grow'
    else:
        return 'uncertain'


def evaluate_prediction(prediction, s_current, s_future):
    """
    Check if prediction was correct.
    """
    delta = s_future - s_current
    
    if prediction == 'will_rise':
        return delta > 0.03
    elif prediction == 'will_decline':
        return delta < -0.03
    elif prediction == 'will_stay_stable':
        return abs(delta) < 0.08
    elif prediction == 'will_grow':
        return s_future > s_current
    else:
        return None


def main():
    print("="*70)
    print("PREDICTION VALIDATION WITH REAL DATA")
    print("="*70)
    
    # Load data for key years
    years = [2015, 2020, 2024]
    raw_data = load_stability_data(years)
    
    # Extract edge stability
    stability = {}
    for year in years:
        stability[year] = extract_edge_stability(raw_data[year])
        print(f"\n{year}: {len(stability[year])} edges loaded")
    
    if not stability[2020] or not stability[2024]:
        print("\nERROR: Could not load stability data. Checking file structure...")
        for year in years:
            print(f"\n{year} raw data keys: {list(raw_data[year].keys())[:10] if raw_data[year] else 'Empty'}")
        return
    
    # Find common edges (present in both 2020 and 2024)
    edges_2020 = set(stability[2020].keys())
    edges_2024 = set(stability[2024].keys())
    common_edges = edges_2020 & edges_2024
    
    print(f"\n2020 edges: {len(edges_2020)}")
    print(f"2024 edges: {len(edges_2024)}")
    print(f"Common edges: {len(common_edges)}")
    
    # Filter to edges with meaningful stability
    significant_edges = [e for e in common_edges 
                        if stability[2020].get(e, 0) >= 0.10 or stability[2024].get(e, 0) >= 0.10]
    print(f"Significant edges (stability >= 0.10): {len(significant_edges)}")
    
    results = {'correct': [], 'incorrect': [], 'uncertain': []}
    
    print("\n" + "-"*100)
    print(f"{'Edge':<35} {'2015':>6} {'2020':>6} {'2024':>6} {'Trend':>10} {'Prediction':>15} {'Actual':>10} {'Result':>6}")
    print("-"*100)
    
    for edge in sorted(significant_edges)[:50]:  # Top 50 for readability
        s2015 = stability[2015].get(edge, 0)
        s2020 = stability[2020].get(edge, 0)
        s2024 = stability[2024].get(edge, 0)
        
        # Classify 2015->2020 trend
        trend = classify_trend(s2015, s2020)
        
        # Predict 2024
        prediction = predict_future(trend, s2020)
        
        # Actual 2020->2024 change
        delta_actual = s2024 - s2020
        if delta_actual > 0.03:
            actual = 'rose'
        elif delta_actual < -0.03:
            actual = 'declined'
        else:
            actual = 'stable'
        
        # Evaluate
        is_correct = evaluate_prediction(prediction, s2020, s2024)
        
        if is_correct is None:
            result = '?'
            results['uncertain'].append(edge)
        elif is_correct:
            result = 'OK'
            results['correct'].append(edge)
        else:
            result = 'NG'
            results['incorrect'].append(edge)
        
        print(f"{edge:<35} {s2015:>6.2f} {s2020:>6.2f} {s2024:>6.2f} {trend:>10} {prediction:>15} {actual:>10} {result:>6}")
    
    # Summary
    total_evaluated = len(results['correct']) + len(results['incorrect'])
    accuracy = len(results['correct']) / total_evaluated * 100 if total_evaluated > 0 else 0
    
    print("\n" + "="*70)
    print("## SUMMARY")
    print("="*70)
    print(f"\nTotal edges analyzed: {len(significant_edges)}")
    print(f"Predictions evaluated: {total_evaluated}")
    print(f"Correct:   {len(results['correct'])} ({accuracy:.1f}%)")
    print(f"Incorrect: {len(results['incorrect'])} ({100-accuracy:.1f}%)")
    print(f"Uncertain: {len(results['uncertain'])}")
    
    # Breakdown by prediction type
    print("\n### Breakdown by Trend Type:")
    
    # Count by trend
    trend_stats = defaultdict(lambda: {'correct': 0, 'incorrect': 0})
    for edge in results['correct']:
        s2015 = stability[2015].get(edge, 0)
        s2020 = stability[2020].get(edge, 0)
        trend = classify_trend(s2015, s2020)
        trend_stats[trend]['correct'] += 1
    for edge in results['incorrect']:
        s2015 = stability[2015].get(edge, 0)
        s2020 = stability[2020].get(edge, 0)
        trend = classify_trend(s2015, s2020)
        trend_stats[trend]['incorrect'] += 1
    
    for trend, stats in trend_stats.items():
        total = stats['correct'] + stats['incorrect']
        acc = stats['correct'] / total * 100 if total > 0 else 0
        print(f"  {trend:>10}: {stats['correct']}/{total} ({acc:.0f}%)")
    
    # Save results
    output = {
        "accuracy": accuracy,
        "total_evaluated": total_evaluated,
        "correct_count": len(results['correct']),
        "incorrect_count": len(results['incorrect']),
        "uncertain_count": len(results['uncertain']),
        "correct_edges": results['correct'][:20],
        "incorrect_edges": results['incorrect'][:20],
        "trend_breakdown": dict(trend_stats),
    }
    
    output_path = Path("results/prediction_validation_real.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
