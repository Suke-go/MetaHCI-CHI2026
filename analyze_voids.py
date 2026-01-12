"""Analyze TDA void boundaries from 2015 results."""
import json
from pathlib import Path

def main():
    path = Path("results/experiments/fullpapers/2015/voids/void_boundaries.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    
    boundaries = data.get("boundaries", [])
    
    print("=== TDA Void Analysis (2015 CHI+UIST) ===\n")
    print(f"Total Voids detected (H2): {len(boundaries)}\n")
    
    for i, item in enumerate(boundaries[:10]):
        void_info = item.get("void", {})
        papers = item.get("boundary_papers", [])
        
        print(f"--- Void {i+1} ---")
        print(f"Birth: {void_info.get('birth', 'N/A')}")
        print(f"Death: {void_info.get('death', 'N/A')}")
        print(f"Persistence: {void_info.get('persistence', 'N/A')}")
        print(f"Boundary papers: {len(papers)} papers")
        
        # Count venues
        chi_papers = [p for p in papers if p.get('venue') == 'chi']
        uist_papers = [p for p in papers if p.get('venue') == 'uist']
        print(f"  - CHI: {len(chi_papers)}, UIST: {len(uist_papers)}")
        
        print("Sample boundary papers:")
        for p in papers[:5]:
            title = p.get('title', 'Unknown')
            venue = p.get('venue', 'unknown').upper()
            print(f"  * [{venue}] {title}")
        print()

if __name__ == "__main__":
    main()
