"""
NLP Feature Extraction from Pathology Reports
==============================================
Extracts structured features from free-text pathology reports.
"""

import pandas as pd
import numpy as np
import re


def extract_nlp_features(df):
    """Extract NLP features from pathology report text"""
    print("\n🧠 Extracting NLP features from pathology reports...")

    nlp_features = pd.DataFrame(index=df.index)

    # Find text columns
    text_col = None
    for col in ['Full Text', 'Final diagnosis and diagnostic note']:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        print("   ⚠️ No pathology report text column found")
        return nlp_features

    text = df[text_col].fillna('').astype(str).str.lower()
    print(f"   Using column: {text_col}")
    print(f"   Non-empty reports: {(text.str.len() > 10).sum()}")

    # =========================================================
    # 1. CELLULARITY
    # =========================================================
    nlp_features['nlp_hypercellular'] = text.apply(
        lambda x: 1 if any(w in x for w in ['hypercellular', 'hyper-cellular', 'hypercellularity']) else 0
    )
    nlp_features['nlp_hypocellular'] = text.apply(
        lambda x: 1 if any(w in x for w in ['hypocellular', 'hypo-cellular', 'hypocellularity']) else 0
    )
    nlp_features['nlp_normocellular'] = text.apply(
        lambda x: 1 if any(w in x for w in ['normocellular', 'normo-cellular', 'normocellularity']) else 0
    )

    # Extract cellularity percentage
    def extract_cellularity_pct(txt):
        patterns = [
            r'cellularity[:\s]+(?:approximately\s+)?(\d+)\s*%',
            r'(\d+)\s*%\s*cellular',
            r'cellularity\s+(?:of\s+)?(\d+)',
        ]
        for p in patterns:
            match = re.search(p, txt)
            if match:
                try:
                    return float(match.group(1))
                except:
                    pass
        return 0

    nlp_features['nlp_cellularity_pct'] = text.apply(extract_cellularity_pct)

    # =========================================================
    # 2. DYSPLASIA
    # =========================================================
    nlp_features['nlp_dysplasia'] = text.apply(
        lambda x: 1 if 'dysplasia' in x or 'dysplastic' in x else 0
    )
    nlp_features['nlp_erythroid_dysplasia'] = text.apply(
        lambda x: 1 if any(w in x for w in ['erythroid dysplasia', 'dyserythropoiesis',
                                              'megaloblastoid', 'nuclear budding']) else 0
    )
    nlp_features['nlp_granulocytic_dysplasia'] = text.apply(
        lambda x: 1 if any(w in x for w in ['granulocytic dysplasia', 'dysgranulopoiesis',
                                              'hypogranular', 'pseudo-pelger', 'pelger-huet',
                                              'hypolobated']) else 0
    )
    nlp_features['nlp_megakaryocytic_dysplasia'] = text.apply(
        lambda x: 1 if any(w in x for w in ['megakaryocytic dysplasia', 'dysmegakaryopoiesis',
                                              'hypolobated megakaryocyte', 'small megakaryocyte',
                                              'micromegakaryocyte']) else 0
    )
    nlp_features['nlp_multilineage_dysplasia'] = text.apply(
        lambda x: 1 if any(w in x for w in ['multilineage dysplasia', 'trilineage dysplasia',
                                              'multi-lineage', 'three lineage']) else 0
    )

    # Count dysplastic lineages
    nlp_features['nlp_dysplasia_lineages'] = (
        nlp_features['nlp_erythroid_dysplasia'] +
        nlp_features['nlp_granulocytic_dysplasia'] +
        nlp_features['nlp_megakaryocytic_dysplasia']
    )

    # =========================================================
    # 3. FIBROSIS
    # =========================================================
    nlp_features['nlp_fibrosis'] = text.apply(
        lambda x: 1 if any(w in x for w in ['fibrosis', 'fibrotic', 'reticulin']) else 0
    )

    def extract_fibrosis_grade(txt):
        patterns = [
            r'(?:mf|fibrosis)[- ]?(?:grade\s*)?(\d)',
            r'grade\s*(\d)\s*(?:of\s*3)?\s*(?:fibrosis|reticulin)',
            r'reticulin\s+(\d)',
        ]
        for p in patterns:
            match = re.search(p, txt)
            if match:
                try:
                    return int(match.group(1))
                except:
                    pass
        return 0

    nlp_features['nlp_fibrosis_grade'] = text.apply(extract_fibrosis_grade)

    # =========================================================
    # 4. RING SIDEROBLASTS
    # =========================================================
    nlp_features['nlp_ring_sideroblasts'] = text.apply(
        lambda x: 1 if 'ring sideroblast' in x or 'ringed sideroblast' in x else 0
    )

    def extract_ring_sideroblast_pct(txt):
        patterns = [
            r'ring(?:ed)?\s+sideroblasts?\s*(?:comprise|represent|constitute)?\s*(?:approximately\s+)?(\d+)\s*%',
            r'(\d+)\s*%\s*ring(?:ed)?\s+sideroblasts?',
        ]
        for p in patterns:
            match = re.search(p, txt)
            if match:
                try:
                    return float(match.group(1))
                except:
                    pass
        return 0

    nlp_features['nlp_ring_sideroblast_pct'] = text.apply(extract_ring_sideroblast_pct)

    # =========================================================
    # 5. BLAST MENTIONS
    # =========================================================
    def extract_text_blast_pct(txt):
        patterns = [
            r'blasts?\s*(?:comprise|represent|constitute|account for)?\s*(?:approximately\s+)?(\d+\.?\d*)\s*%',
            r'(\d+\.?\d*)\s*%\s*blasts?',
        ]
        for p in patterns:
            match = re.search(p, txt)
            if match:
                try:
                    return float(match.group(1))
                except:
                    pass
        return 0

    nlp_features['nlp_blast_pct_text'] = text.apply(extract_text_blast_pct)

    nlp_features['nlp_increased_blasts'] = text.apply(
        lambda x: 1 if any(w in x for w in ['increased blasts', 'excess blasts',
                                              'blast increase', 'elevated blasts']) else 0
    )

    # =========================================================
    # 6. AUER RODS
    # =========================================================
    nlp_features['nlp_auer_rods'] = text.apply(
        lambda x: 1 if 'auer rod' in x or 'auer bodies' in x else 0
    )

    # =========================================================
    # 7. IRON STORES
    # =========================================================
    nlp_features['nlp_iron_increased'] = text.apply(
        lambda x: 1 if any(w in x for w in ['increased iron', 'iron overload',
                                              'increased storage iron']) else 0
    )
    nlp_features['nlp_iron_decreased'] = text.apply(
        lambda x: 1 if any(w in x for w in ['decreased iron', 'iron deficient',
                                              'absent iron stores']) else 0
    )

    # =========================================================
    # 8. SPECIFIC FINDINGS
    # =========================================================
    nlp_features['nlp_splenomegaly'] = text.apply(
        lambda x: 1 if 'splenomegaly' in x or 'enlarged spleen' in x else 0
    )
    nlp_features['nlp_hepatomegaly'] = text.apply(
        lambda x: 1 if 'hepatomegaly' in x or 'enlarged liver' in x else 0
    )
    nlp_features['nlp_lymphadenopathy'] = text.apply(
        lambda x: 1 if 'lymphadenopathy' in x else 0
    )

    # =========================================================
    # 9. TREATMENT RESPONSE KEYWORDS
    # =========================================================
    nlp_features['nlp_remission'] = text.apply(
        lambda x: 1 if any(w in x for w in ['remission', 'complete response', 'cr ',
                                              'morphologic remission']) else 0
    )
    nlp_features['nlp_refractory'] = text.apply(
        lambda x: 1 if any(w in x for w in ['refractory', 'resistant', 'progressive disease',
                                              'treatment failure']) else 0
    )
    nlp_features['nlp_relapse'] = text.apply(
        lambda x: 1 if any(w in x for w in ['relapse', 'recurrence', 'recurrent']) else 0
    )

    # =========================================================
    # 10. THERAPY MENTIONS
    # =========================================================
    nlp_features['nlp_prior_chemo'] = text.apply(
        lambda x: 1 if any(w in x for w in ['chemotherapy', 'prior treatment',
                                              'post-treatment', 'status post']) else 0
    )
    nlp_features['nlp_transplant_mention'] = text.apply(
        lambda x: 1 if any(w in x for w in ['transplant', 'allogeneic', 'autologous',
                                              'engraftment', 'donor']) else 0
    )
    nlp_features['nlp_hma_mention'] = text.apply(
        lambda x: 1 if any(w in x for w in ['azacitidine', 'decitabine', 'vidaza',
                                              'dacogen', 'hypomethylating']) else 0
    )

    # =========================================================
    # 11. REPORT COMPLEXITY (text statistics)
    # =========================================================
    nlp_features['nlp_report_length'] = text.str.len()
    nlp_features['nlp_word_count'] = text.str.split().str.len().fillna(0)

    # Count medical terms as complexity proxy
    medical_terms = ['dysplasia', 'blast', 'cytopenia', 'mutation', 'translocation',
                     'deletion', 'monosomy', 'trisomy', 'inversion', 'rearrangement',
                     'proliferation', 'differentiation', 'maturation', 'morphology']
    nlp_features['nlp_medical_term_count'] = text.apply(
        lambda x: sum(1 for t in medical_terms if t in x)
    )

    # =========================================================
    # 12. PROGNOSIS KEYWORDS
    # =========================================================
    nlp_features['nlp_adverse_mention'] = text.apply(
        lambda x: 1 if any(w in x for w in ['adverse', 'poor prognosis', 'unfavorable',
                                              'high risk', 'aggressive']) else 0
    )
    nlp_features['nlp_favorable_mention'] = text.apply(
        lambda x: 1 if any(w in x for w in ['favorable', 'good prognosis', 'low risk',
                                              'indolent']) else 0
    )

    # Fill NaN
    nlp_features = nlp_features.fillna(0)

    # Summary
    n_features = len(nlp_features.columns)
    n_nonzero = (nlp_features.sum(axis=1) > 0).sum()
    print(f"   ✅ Extracted {n_features} NLP features")
    print(f"   Reports with extracted features: {n_nonzero}")

    print(f"\n   NLP Feature Summary:")
    for col in nlp_features.columns:
        n_pos = (nlp_features[col] > 0).sum()
        if n_pos > 0:
            print(f"   {col:<35s}: {n_pos:>5d} positive")

    return nlp_features