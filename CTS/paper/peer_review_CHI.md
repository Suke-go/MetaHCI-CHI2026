# Peer Review: Topological Bridges in HCI Research
**Paper**: Topological Bridges: Detecting Cross-Cluster Concept Relationships in HCI Research via Persistent Homology  
**Target Venue**: CHI 2026  
**Review Date**: 2025-01-XX

---

## Overall Assessment

**Recommendation**: Major Revision Required

This paper presents a novel application of Topological Data Analysis (TDA) to bibliometric research, aiming to detect "bridge pairs" between research domains before they become established. While the core idea is intellectually interesting and the methodological approach is sophisticated, the paper requires significant revisions to meet CHI's standards for clarity, evaluation rigor, and practical contribution to the HCI community.

---

## Summary

The authors propose using persistent homology (specifically H₁ features) to identify "topological bridges" - concept pairs that span structural voids between different research domains in HCI literature. The method is evaluated on ~30,000 papers from CHI, UIST, CSCW, and UbiComp (1999-2024). The central claim is that TDA detects cross-domain connections 1-3 years earlier than frequency-based baselines (Louvain cross-edges, Edge Betweenness), with a median lead time of 2.0 years (IQR: 1.0-3.0) for 267 bridges detected in 2010-2020.

---

## Major Strengths

1. **Novel Methodology**: The application of persistent homology to bibliometric analysis is creative and well-motivated. The connection between H₁ loops and structural gaps between domains is conceptually sound.

2. **Rigorous Technical Framework**: The mathematical exposition (Section 3.2) is clear and appropriately detailed for a CHI audience. The community-based definition of bridges (combining Louvain communities with persistent homology) addresses an important limitation of pure topological methods.

3. **Null Model Validation**: The weight-shuffling null model test is appropriate and provides evidence that the observed topological structure is non-random (p<0.01).

4. **Large-Scale Evaluation**: The dataset (26 years, ~30k papers) provides substantial empirical grounding for the claims.

5. **Ethical Considerations**: The discussion of potential "performativity of metrics" (Section 7.2) demonstrates thoughtful reflection on the implications of the work.

---

## Major Concerns

### 1. **Evaluation Design: Baselines Are Not Comparable**

**Critical Issue**: The comparison methodology (Section 4) has fundamental flaws:

- **Different Ranking Mechanisms**: H₁ method ranks by "bootstrap Support," while Louvain ranks by "cosine similarity" and Betweenness ranks by "edge betweenness centrality." These are fundamentally different ranking criteria, making direct comparison invalid.

- **Inconsistent Candidate Sets**: Each method outputs a "top-50" set, but the selection criteria differ. H₁ selects boundary edges from persistent cycles, Louvain selects cross-community edges by similarity, Betweenness selects high-centrality edges. The methods are operating on different conceptual spaces.

- **What Should Be Compared**: A fair comparison would rank ALL edges by a unified metric (e.g., predictive probability of future integration) and compare ROC-AUC or precision-recall curves, not arbitrary "top-50" sets.

**Required Fix**: Redesign the evaluation to:
  1. Define a unified ground truth (future integration events)
  2. Score ALL candidate edges by each method's relevance score
  3. Compare ROC-AUC, Precision@K curves, or time-to-detection distributions
  4. Consider a learning-to-rank approach where each method produces a score, then compare scores on held-out validation sets

### 2. **Circular Reasoning in Community Definition**

The bridge identification relies on Louvain communities at a "separation scale" ε_sep. However:

- The scale ε_sep is chosen to "maximize modularity," which is inherently a clustering objective
- A bridge is defined as spanning two communities, so the method is essentially finding "cross-community edges" at a specific scale
- The topological component (H₁ persistence) may be redundant if community structure already captures the cross-domain nature

**Question**: How much does H₁ add beyond simply taking cross-community edges at ε_sep? A controlled experiment removing the topological component would clarify the contribution.

**Required Analysis**: Compare:
  - H₁ boundary edges (current method)
  - Random cross-community edges at ε_sep
  - Cross-community edges ranked by edge weight
  This would isolate the specific value of persistent homology.

### 3. **Evaluation Metrics Are Ill-Defined**

**"Integrated Pairs" Definition**: The threshold (≥5 papers) appears arbitrary:
- Why 5? How sensitive are results to this threshold?
- Table 1 shows results are robust to θ ∈ {3, 5, 10}, but this should be in the main text with justification
- The success rate (37.5% vs 9.0%/22.5%) is impressive, but what is the baseline rate? If random selection achieves 5-10%, then 37.5% is meaningful; if random achieves 1%, then all methods perform poorly.

**"Growing Pairs" Definition**: Not clearly defined in the main text. Is this log-ratio? Relative growth? Without definition, readers cannot assess the metric's validity.

**Required Additions**:
  1. Report baseline/random performance for all metrics
  2. Define "Growing Pairs" in the methodology section
  3. Include sensitivity analysis for integration thresholds in main results
  4. Consider temporal validation (e.g., predicting 2018-2020 from pre-2018 data)

### 4. **Lead Time Calculation May Be Biased**

The median lead time of 2.0 years is presented as evidence of early detection, but:

- **Censoring**: 13.9% of bridges are right-censored (not integrated by 2024). How does this affect the median estimate? If censored bridges would integrate later, the true median could be higher.

- **Selection Bias**: The analysis only considers bridges detected in 2010-2020. If H₁ systematically fails to detect bridges that integrate quickly (within 1 year), those cases are excluded from the calculation, biasing the lead time upward.

- **Validation Window**: The observation period ends at 2024. For bridges detected in 2019-2020, only 4-5 years of follow-up is available. Late integration cases may be censored.

**Required Analysis**:
  1. Kaplan-Meier survival curves to account for censoring
  2. Sensitivity analysis with different detection windows
  3. Compare lead time distribution against a null model (e.g., random edge selection)

### 5. **Limited Case Study Validation**

Two case studies are presented (VR-Therapy success, Blockchain-HCI failure), but:
- Only 2 examples out of 267 bridges is insufficient
- No systematic qualitative validation of a random sample
- The "Recent Example" (learning-copyright, 2022) has insufficient follow-up time (only 2 years) to validate

**Required Addition**: Systematic qualitative analysis of a stratified sample (e.g., 20-30 bridges: 10 integrated, 10 decayed, 10 censored) with expert evaluation of whether the predicted bridges represent meaningful cross-domain opportunities.

### 6. **Conceptual Contribution to HCI Is Unclear**

**Key Question**: What does this work enable for HCI researchers that existing methods do not?

The paper frames this as a "bibliometric tool," but:
- No user study or evaluation with actual researchers
- No demonstration of how a researcher would use this in practice
- The "practical value" mentioned in the introduction (finding opportunities, funding allocation) is not validated

**Options for Improvement**:
  1. **Tool Evaluation**: Build an interactive tool and conduct a user study
  2. **Retrospective Validation**: Demonstrate that historical "bridge pairs" identified by the method correspond to actual research programs that emerged
  3. **Focus on Insight**: Reframe as a descriptive analysis rather than a predictive tool, emphasizing the structural insights about HCI's evolution

### 7. **Technical Limitations Are Understated**

**Word2Vec Limitations**: The paper notes static embeddings may conflate polysemy, but this is a critical limitation:
- "AI" in 2010 (expert systems) vs 2023 (LLMs) has fundamentally different meanings
- "VR" context changes dramatically (gaming → healthcare → social)
- How does semantic drift affect bridge detection? A temporal embedding model (TWEC, as mentioned in README) would be more appropriate.

**Required Analysis**:
  1. Quantify semantic drift for key concepts over time
  2. Compare results using static vs temporal embeddings
  3. Consider if bridge detection is confounded by meaning changes

**Computational Constraints**: The k-NN approximation (k=15) is motivated by computational efficiency, but:
- How does k affect results? The paper mentions validation for k ∈ {10, 15, 20} but results are not shown
- What is the trade-off between accuracy and efficiency? For a bibliometric tool, runtime may not be as critical

---

## Minor Issues

### 8. **Writing and Presentation**

- **Abstract**: The abstract is dense and hard to follow. Consider restructuring to: (1) problem, (2) method, (3) result, (4) implication.

- **Figure Quality**: The teaser figure (Figure 1) description is helpful, but the figure itself is not included in the LaTeX. Ensure high-quality visualizations are provided.

- **Table 1**: The comparison table is clear, but consider adding confidence intervals or significance tests for the percentage differences.

- **Algorithm Presentation**: Algorithm 1 is clear, but consider adding time complexity analysis (even if approximate).

### 9. **Related Work Gaps**

- **Recent TDA Applications**: The TDA section (Section 2.2) is brief. Consider discussing recent applications in text analysis (e.g., TopoWordNet, topological word embeddings for polysemy).

- **Bibliometric Prediction**: Missing discussion of machine learning approaches to research trend prediction (e.g., citation prediction, topic evolution models).

- **Graph-Based Baselines**: Consider comparing against more sophisticated graph methods (e.g., node2vec embeddings, graph neural networks).

### 10. **Methodological Details**

- **Parameter Selection**: Many parameters (k=15, persistence threshold=0.05, integration threshold=5) appear heuristic. Justify with sensitivity analysis or cross-validation.

- **Bootstrap Methodology**: The bootstrap resampling (20 iterations, 80% data) is described but not fully explained. Why 20 iterations? Why 80%? Report convergence diagnostics.

- **Temporal Validation**: The "rolling backtest" uses 4 windows (2012, 2014, 2016, 2018), but why these specific years? A systematic year-by-year analysis would be more convincing.

### 11. **Statistical Rigor**

- **Multiple Comparisons**: With 4 validation windows and multiple metrics, correction for multiple comparisons may be needed (e.g., Bonferroni, FDR).

- **Effect Sizes**: Cohen's d=1.2 is mentioned for Integrated Pairs, but effect sizes for other comparisons are not reported. Include comprehensive effect size reporting.

- **Reproducibility**: Consider releasing code and data (with appropriate anonymization) to facilitate replication.

---

## Specific Technical Comments

### Section 3.1 (Data Pipeline)

- Line 140: "rare concepts (<5 papers)" - clarify if this is per year or cumulative. The filtering strategy affects which concepts are included.

- Line 144: "angular distance" - specify: 1 - cosine similarity? arccos(cosine similarity)?

### Section 3.2 (Mathematical Background)

- Line 149: The Vietoris-Rips complex explanation is clear, but consider adding a small diagram or example (e.g., 4 points forming a loop).

- Line 153: Sensitivity analysis "confirmed stability (Jaccard similarity > 0.85)" - report the full results in supplementary material or main text. What happens at thresholds outside [0.025, 0.075]?

### Section 4 (Evaluation Study Design)

- Line 198: "weight-shuffling null model" - clarify: are edge weights permuted while preserving the graph structure? This is mentioned but not fully described.

- Line 203: The ranking by "bootstrap Support" is novel but needs justification. Why not rank by persistence directly? The bootstrap adds robustness but also complexity.

### Section 5 (Results)

- Line 211: 78% cross-CCS category connections - this is compelling, but what is the baseline? If 60% of all concept pairs cross categories, then 78% is only slightly better.

- Line 213: Null model test (p=1/101) - report the full distribution, not just mean and SD. A histogram would be informative.

- Table 1: Consider adding a "Random Baseline" row for comparison.

- Line 241: Lead time analysis - consider plotting survival curves (Kaplan-Meier) for integrated vs censored bridges.

### Section 6 (Discussion)

- Line 260: "Explaining the Algorithm" - this section is insightful but could be expanded. Provide a concrete example of how a researcher would interpret a bridge score.

- Line 266: Limitations section is good, but consider adding:
  - Computational scalability (how does it scale beyond 30k papers?)
  - Domain specificity (would this work for other fields, or is it HCI-specific?)

---

## Recommendations for Revision

### High Priority (Must Address)

1. **Redesign evaluation methodology** (Section 4) to enable fair comparison with baselines
2. **Clarify the unique contribution of H₁** beyond community-based filtering
3. **Provide baseline/random performance** for all metrics
4. **Add systematic qualitative validation** (case studies of 20-30 bridges)
5. **Address censoring in lead time analysis** (Kaplan-Meier survival analysis)
6. **Justify parameter choices** with sensitivity analysis

### Medium Priority (Should Address)

7. **Expand related work** (recent TDA, ML-based bibliometrics)
8. **Improve writing clarity** (especially abstract and introduction)
9. **Add effect sizes** and statistical tests for all comparisons
10. **Consider temporal embeddings** (Word2Vec vs TWEC comparison)

### Low Priority (Nice to Have)

11. **Interactive tool demonstration** (if reframing as a practical tool)
12. **Extended case studies** with expert evaluation
13. **Code/data release** for reproducibility
14. **Visualization improvements** (figures, diagrams)

---

## Final Comments

This paper tackles an interesting problem with sophisticated methodology, but the evaluation framework needs substantial revision to support the central claims. The core idea—using topological structure to detect structural gaps between domains—is sound, but the paper needs to:

1. **Prove the value of topology** beyond community detection
2. **Provide fair, rigorous evaluation** with comparable baselines
3. **Demonstrate practical utility** for HCI researchers (or reframe as pure methods contribution)

With these revisions, the paper could make a valuable contribution to CHI, particularly if positioned as a methodological innovation in bibliometric analysis. The current version is not yet ready for publication, but the foundation is strong.

**Estimated Revision Time**: 2-3 months for major revisions

**Suggested Reviewer Expertise**: Topological Data Analysis, Bibliometrics, Network Analysis, HCI Research Methods




