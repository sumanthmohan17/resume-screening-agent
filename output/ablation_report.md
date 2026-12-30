# Ranking Ablation Report — Junior AI Research Associate (NLP & Applied LLMs)

Compares lexical baseline (**TF-IDF**), dense semantic similarity (**BAAI/bge-small-en-v1.5**), and the final **Hybrid Score** (with structured rubric & stuffing penalty).

| Hybrid Rank | Candidate | Hybrid | TF-IDF Sim (Rank) | Semantic Sim (Rank) | Req Skills | Exp (yrs) | Flag |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Arjun Nair (`pdf`) | **84.4** | 0.165 (#2) | 0.764 (#6) | 11/11 | 3.6 | - |
| 2 | Priya Menon (`docx`) | **82.8** | 0.173 (#1) | 0.787 (#3) | 10/11 | 3.0 | - |
| 3 | Ananya Sharma (`txt`) | **78.8** | 0.134 (#5) | 0.811 (#1) | 11/11 | 1.1 | - |
| 4 | Meera Iyer (`pdf`) | **77.1** | 0.115 (#6) | 0.780 (#4) | 11/11 | 2.6 | - |
| 5 | Siddharth Joshi (`pdf`) | **72.1** | 0.137 (#4) | 0.733 (#8) | 10/11 | 3.6 | - |
| 6 | Tanya Kapoor (`txt`) | **66.0** | 0.110 (#7) | 0.767 (#5) | 6/11 | 1.6 | - |
| 7 | Vikram Deshmukh (`docx`) | **58.1** | 0.066 (#9) | 0.720 (#10) | 7/11 | 5.0 | - |
| 8 | Sneha Patel (`txt`) | **57.1** | 0.160 (#3) | 0.795 (#2) | 11/11 | 2.0 | STUFFING |
| 9 | Karthik Reddy (`pdf`) | **55.0** | 0.088 (#8) | 0.750 (#7) | 4/11 | 3.6 | - |
| 10 | Dev Bhattacharya (`docx`) | **51.1** | 0.055 (#11) | 0.706 (#11) | 4/11 | 3.5 | - |
| 11 | Rohan Kulkarni (`txt`) | **48.8** | 0.063 (#10) | 0.730 (#9) | 3/11 | 4.5 | - |
| 12 | Kavya Rao (`pdf`) | **36.7** | 0.030 (#12) | 0.652 (#13) | 3/11 | 2.6 | - |
| 13 | Farhan Siddiqui (`txt`) | **33.8** | 0.017 (#13) | 0.669 (#12) | 1/11 | 2.7 | - |
| 14 | Neha Verma (`docx`) | **29.4** | 0.004 (#14) | 0.651 (#14) | 0/11 | 4.0 | - |

## Key Rank Shifts (Δ ≥ 2)
- **Arjun Nair**: Hybrid #1, TF-IDF #2, Semantic #6
- **Priya Menon**: Hybrid #2, TF-IDF #1, Semantic #3
- **Ananya Sharma**: Hybrid #3, TF-IDF #5, Semantic #1
- **Meera Iyer**: Hybrid #4, TF-IDF #6, Semantic #4
- **Siddharth Joshi**: Hybrid #5, TF-IDF #4, Semantic #8
- **Tanya Kapoor**: Hybrid #6, TF-IDF #7, Semantic #5
- **Vikram Deshmukh**: Hybrid #7, TF-IDF #9, Semantic #10
- **Sneha Patel**: Hybrid #8, TF-IDF #3, Semantic #2 — *Keyword stuffing detected: adjacent duplicates [python (4x), pytorch (3x), nlp (3x), llm (3x), rag (3x)]; extreme repeated skills [python (7x), nlp (6x), pytorch (6x), transformers (6x), rag (6x)]; extreme skill-keyword density (49%)*
