# Weight Sensitivity Report (±0.05 Perturbations)

Baseline Top 5: **Arjun Nair → Priya Menon → Ananya Sharma → Meera Iyer → Siddharth Joshi**

- Scenarios tested: **12** (±0.05 on each of the 6 weights, re-normalized)
- Top-5 membership unchanged (5/5 overlap): **12/12**
- Exact Top-5 ordering unchanged: **12/12**

| Perturbed Weight | Shift | Effective Weight | Top-5 Overlap | Exact Order? | Swaps |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `semantic_similarity` | `-0.05` | 0.263 | 5/5 | Yes | - |
| `semantic_similarity` | `+0.05` | 0.333 | 5/5 | Yes | - |
| `tfidf_similarity` | `-0.05` | 0.105 | 5/5 | Yes | - |
| `tfidf_similarity` | `+0.05` | 0.190 | 5/5 | Yes | - |
| `required_skills` | `-0.05` | 0.211 | 5/5 | Yes | - |
| `required_skills` | `+0.05` | 0.286 | 5/5 | Yes | - |
| `preferred_skills` | `-0.05` | 0.053 | 5/5 | Yes | - |
| `preferred_skills` | `+0.05` | 0.143 | 5/5 | Yes | - |
| `experience` | `-0.05` | 0.074 | 5/5 | Yes | - |
| `experience` | `+0.05` | 0.162 | 5/5 | Yes | - |
| `education` | `-0.05` | 0.032 | 5/5 | Yes | - |
| `education` | `+0.05` | 0.124 | 5/5 | Yes | - |
