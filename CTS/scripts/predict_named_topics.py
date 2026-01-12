"""
Topic-Level Prediction Validation with Named Topics
====================================================
Uses results/bootstrap/ data with meaningful topic names.
"""

import json
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("results/bootstrap")

TARGET_YEARS = [2010, 2015, 2020, 2024]
TOPICS = ['interaction', 'visualization', 'accessibility', 'mobile', 'social', 
          'privacy', 'health', 'learning', 'gaming', 'ai_ml']


def load_topic_data():
    """Load H1 complexity for each topic across years."""
    data = defaultdict(dict)
    
    for year in TARGET_YEARS:
        filepath = RESULTS_DIR / f"bootstrap_stability_{year}.json"
        if not filepath.exists():
            print(f"Warning: {year} not found")
            continue
        
        with open(filepath, 'r') as f:
            year_data = json.load(f)
        
        for topic in TOPICS:
            if topic in year_data:
                h1 = year_data[topic].get('h1_complexity', {})
                if isinstance(h1, dict):
                    data[topic][year] = h1.get('mean', 0)
                else:
                    data[topic][year] = float(h1) if h1 else 0
    
    return data


def main():
    print("="*80)
    print("TOPIC-LEVEL PREDICTION VALIDATION (NAMED TOPICS)")
    print("="*80)
    
    data = load_topic_data()
    
    print(f"\n{'Topic':<15} {'2010':>10} {'2015':>10} {'2020':>10} {'2024':>10} {'10->15':>10} {'15->20':>10} {'20->24':>10}")
    print("-"*100)
    
    predictions = []
    
    for topic in TOPICS:
        v2010 = data[topic].get(2010, 0)
        v2015 = data[topic].get(2015, 0)
        v2020 = data[topic].get(2020, 0)
        v2024 = data[topic].get(2024, 0)
        
        d_10_15 = v2015 - v2010
        d_15_20 = v2020 - v2015
        d_20_24 = v2024 - v2020
        
        print(f"{topic:<15} {v2010:>10.4f} {v2015:>10.4f} {v2020:>10.4f} {v2024:>10.4f} {d_10_15:>+10.4f} {d_15_20:>+10.4f} {d_20_24:>+10.4f}")
        
        # Classify 2015->2020 trend
        if d_15_20 > 0.01:
            past_trend = 'RISING'
        elif d_15_20 < -0.01:
            past_trend = 'FALLING'
        else:
            past_trend = 'STABLE'
        
        # Predict
        if past_trend == 'RISING':
            prediction = 'WILL_RISE'
        elif past_trend == 'FALLING':
            prediction = 'WILL_FALL'
        else:
            prediction = 'WILL_STAY'
        
        # Actual
        if d_20_24 > 0.01:
            actual = 'ROSE'
        elif d_20_24 < -0.01:
            actual = 'FELL'
        else:
            actual = 'STAYED'
        
        # Check
        correct = (
            (prediction == 'WILL_RISE' and actual == 'ROSE') or
            (prediction == 'WILL_FALL' and actual == 'FELL') or
            (prediction == 'WILL_STAY' and actual == 'STAYED')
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
    print("\n" + "="*80)
    print("PREDICTION RESULTS (2015->2020 trend to predict 2024)")
    print("="*80)
    
    print(f"\n{'Topic':<15} {'Past':>10} {'Predict':>12} {'Actual':>10} {'Result':>10}")
    print("-"*60)
    
    for p in predictions:
        result = 'OK' if p['correct'] else 'NG'
        print(f"{p['topic']:<15} {p['past_trend']:>10} {p['prediction']:>12} {p['actual']:>10} {result:>10}")
    
    correct_count = sum(1 for p in predictions if p['correct'])
    total = len(predictions)
    accuracy = correct_count / total * 100
    
    print("\n" + "="*80)
    print(f"ACCURACY: {correct_count}/{total} = {accuracy:.1f}%")
    print("="*80)
    
    # Detailed analysis
    print("\nDETAILED ANALYSIS:")
    print("-"*60)
    
    for p in predictions:
        if not p['correct']:
            print(f"  MISS: {p['topic']}")
            print(f"    - Past trend (2015->2020): {p['past_trend']}")
            print(f"    - Predicted: {p['prediction']}, Actual: {p['actual']}")
    
    # Save
    output = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total': total,
        'predictions': predictions
    }
    
    with open("results/prediction_validation_named_topics.json", 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nSaved to: results/prediction_validation_named_topics.json")


if __name__ == "__main__":
    main()
