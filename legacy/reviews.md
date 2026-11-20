# Reviews: IEEE UEMCON 2026, paper #1571338879

Paper: "Trustworthy AI for Banking Cybersecurity Through Risk, Mitigation, and Governance Mapping".
Decision (7 Sep 2026): not accepted. Review text reproduced below without correspondence metadata.

## Regular review 1 — Reject (2)

No evaluation is mentioned. This is the biggest risk. The abstract promises a taxonomy and a mapping but nothing that tests either: no case study, no empirical validation, no expert elicitation, not even a worked deployment. For a research track that's usually fatal on its own. If it's a systematic review, the abstract needs to say so and name the protocol; if it's a framework paper, it needs some form of validation. "Four security-critical domains" are never named. Reviewers dislike unnamed enumeration in an abstract. Name them.

Novelty against existing taxonomies. MITRE ATLAS, the NIST AI RMF's own risk taxonomy, and Microsoft's ML failure-mode work already cover much of this ground, and control-to-NIST mappings are common in industry white papers. The paper has to say explicitly what the banking specificity buys that a general taxonomy doesn't. If it can't, a reviewer will call it aggregation.

The control set looks heterogeneous. PSI is a drift statistic, SHAP an explainability method, two-stage detection an architecture pattern, log chaining an integrity control. Four sensible things, but from four different layers; a reviewer will ask whether the selection was systematic or convenient. Relatedly, PSI is fairly dated against current drift-detection literature, and SHAP has a substantial critique literature around instability and adversarial manipulation of explanations. Engaging with those weaknesses would strengthen the paper considerably; ignoring them invites a reviewer to raise them for you.

The mapping risks being a table. Four frameworks mapped to controls is useful to practitioners but thin as research unless the paper analyses where the frameworks conflict or leave gaps. That analysis is where the contribution would actually live.

Two errors visible in the abstract itself: "CISA Cross-Sector Cybersecurity Performance Goals (CGP)": the acronym is CPG, not CGP. In a paper whose contribution is accurate framework mapping, a transposed acronym in the abstract does real damage to reviewer confidence. "SOC~2": a LaTeX non-breaking space has leaked into the text, which means the abstract wasn't proofread outside the source.

## Regular review 2 — Reject (2)

1. The technical novelty is relatively limited. The paper brings fraud detection, intrusion detection, IAM, conversational AI, mitigations, and governance frameworks together in a useful way, but it does not experimentally validate the proposed taxonomy or demonstrate that the integrated mapping improves security, risk management, or compliance compared with existing approaches.
2. Several mitigation recommendations need stronger banking-specific validation. For example, the fixed IAM risk-score ranges in Table III, the use of demographic-parity constraints, PSI thresholds, SMOTE, and particular authentication responses are presented as practical guidance, but there is limited evidence showing that these choices are appropriate across banking environments.
3. The risk-to-mitigation-to-framework mapping in Table IV is the main contribution, but its construction is largely interpretive.

## Regular review 3 — Accept (3)

- Lack of Empirical Validation: The paper is purely conceptual and qualitative. It lacks empirical validation, benchmark tests, or simulated performance metrics evaluating the effectiveness or latency overhead of the proposed controls in an operational setting.
- Generic PSI Example: The Population Stability Index calculation in Section IV-A serves as a basic illustration rather than a rigorous empirical demonstration on actual transaction or security log datasets.
- Limited Novelty in Technical Contributions: The individual mitigations mentioned (e.g., SMOTE, SHAP, WORM/hash chaining, prompt injection filtering) are standard, established techniques in literature. The core novelty relies strictly on the taxonomy and regulatory synthesis.
- Cost and Operational Impact Omitted: Implementing multi-tiered pipelines, ensemble models, and immutable hash logs introduces computational and storage overhead. The paper acknowledges this briefly in the discussion but fails to provide a quantitative analysis of these operational trade-offs.
