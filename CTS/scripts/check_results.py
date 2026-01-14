import json
from pathlib import Path

result_file = Path("results/revised_evaluation/multi_window_evaluation.json")
with open(result_file, 'r') as f:
    data = json.load(f)

print("="*70)
print("AGGREGATED RESULTS")
print("="*70)
print(f"\nNumber of windows: {data['n_windows']}")

if 'aggregated' in data:
    print("\nIntegrated Raw % (Mean ± Std, CI):")
    print("-"*70)
    for method_name, method_data in data['aggregated'].items():
        if 'integrated_raw' in method_data:
            raw = method_data['integrated_raw']
            print(f"{method_name:25s} {raw['mean']:6.2f}% ± {raw['std']:5.2f}% "
                  f"[CI: {raw['ci_lower']:5.2f}%, {raw['ci_upper']:5.2f}%]")
    
    print("\nIntegrated IDF-Filtered % (Mean ± Std, CI):")
    print("-"*70)
    for method_name, method_data in data['aggregated'].items():
        if 'integrated_idf' in method_data:
            idf = method_data['integrated_idf']
            print(f"{method_name:25s} {idf['mean']:6.2f}% ± {idf['std']:5.2f}% "
                  f"[CI: {idf['ci_lower']:5.2f}%, {idf['ci_upper']:5.2f}%]")
    
    print("\nPermutation Tests (vs H1):")
    print("-"*70)
    for method_name, method_data in data['aggregated'].items():
        if 'permutation_test_vs_h1' in method_data:
            perm = method_data['permutation_test_vs_h1']
            print(f"{method_name:25s} p={perm['p_value']:.4f}, diff={perm['observed_diff']:.2f}%")


