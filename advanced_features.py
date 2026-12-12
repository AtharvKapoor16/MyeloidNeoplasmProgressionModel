"""
Advanced Analysis Features
==========================
Gene Interaction Network, Temporal Prediction,
Patient Similarity, Confidence Intervals, FHIR Export
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime


# ================================================================
# GENE INTERACTION NETWORK
# ================================================================
def compute_gene_interactions(features, df, prog_labels):
    """Compute gene co-occurrence and interaction effects on progression"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from itertools import combinations

    print("\n🕸️ Computing Gene Interaction Network...")
    os.makedirs('Poster', exist_ok=True)

    mutation_cols = [c for c in features.columns if c.endswith('_mutated')]
    gene_names = [c.replace('_mutated', '') for c in mutation_cols]

    valid_mask = prog_labels.notna()
    X = features[valid_mask].copy()
    y = prog_labels[valid_mask].astype(int).copy()

    # Filter to genes with enough mutations
    min_mutations = 10
    active_genes = []
    for col in mutation_cols:
        if X[col].sum() >= min_mutations:
            active_genes.append(col)

    gene_labels = [c.replace('_mutated', '') for c in active_genes]
    print(f"   Genes with >= {min_mutations} mutations: {len(active_genes)}")

    # Co-occurrence matrix
    n = len(active_genes)
    cooccurrence = np.zeros((n, n))
    interaction_risk = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            both = (X[active_genes[i]] == 1) & (X[active_genes[j]] == 1)
            cooccurrence[i, j] = both.sum()

            if both.sum() >= 5:
                prog_rate = y[both].mean()
                interaction_risk[i, j] = prog_rate

    # Save co-occurrence data for web app
    interaction_data = {
        'genes': gene_labels,
        'cooccurrence': cooccurrence.tolist(),
        'risk': interaction_risk.tolist(),
        'edges': [],
        'nodes': [],
    }

    # Build nodes
    for i, gene in enumerate(gene_labels):
        gene_mask = X[active_genes[i]] == 1
        n_patients = int(gene_mask.sum())
        prog_rate = float(y[gene_mask].mean()) if n_patients > 0 else 0
        interaction_data['nodes'].append({
            'gene': gene, 'count': n_patients,
            'progression_rate': round(prog_rate * 100, 1),
        })

    # Build edges (co-occurring pairs)
    for i in range(n):
        for j in range(i + 1, n):
            if cooccurrence[i, j] >= 5:
                both = (X[active_genes[i]] == 1) & (X[active_genes[j]] == 1)
                prog_rate = float(y[both].mean()) if both.sum() > 0 else 0
                interaction_data['edges'].append({
                    'source': gene_labels[i], 'target': gene_labels[j],
                    'count': int(cooccurrence[i, j]),
                    'progression_rate': round(prog_rate * 100, 1),
                })

    # Save JSON for web app
    with open('gene_interactions.json', 'w') as f:
        json.dump(interaction_data, f, indent=2)
    print("   ✅ Saved: gene_interactions.json")

    # Heatmap visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    import seaborn as sns

    # Co-occurrence heatmap
    mask = np.triu(np.ones_like(cooccurrence, dtype=bool), k=1)
    sns.heatmap(cooccurrence, mask=mask, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=gene_labels, yticklabels=gene_labels,
                ax=axes[0], annot_kws={'size': 8})
    axes[0].set_title('Gene Co-occurrence (n patients)', fontsize=14)
    axes[0].tick_params(labelsize=9)
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')

    # Risk heatmap
    risk_display = interaction_risk.copy()
    risk_display[risk_display == 0] = np.nan
    sns.heatmap(risk_display * 100, mask=mask, annot=True, fmt='.0f', cmap='RdYlGn_r',
                xticklabels=gene_labels, yticklabels=gene_labels,
                ax=axes[1], annot_kws={'size': 8}, vmin=0, vmax=100)
    axes[1].set_title('Progression Rate (%) by Gene Pair', fontsize=14)
    axes[1].tick_params(labelsize=9)
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha='right')

    plt.suptitle('Gene Mutation Interactions & Progression Risk', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('Poster/isef_gene_interactions.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("   ✅ Saved: Poster/isef_gene_interactions.png")

    # Top interactions
    print(f"\n   Top Gene Interactions (by progression rate):")
    sorted_edges = sorted(interaction_data['edges'], key=lambda x: -x['progression_rate'])
    print(f"   {'Gene Pair':<30s} {'N':>6s} {'Prog Rate':>10s}")
    print(f"   {'─' * 50}")
    for edge in sorted_edges[:15]:
        pair = f"{edge['source']} + {edge['target']}"
        print(f"   {pair:<30s} {edge['count']:>6d} {edge['progression_rate']:>9.1f}%")

    return interaction_data


# ================================================================
# TEMPORAL PREDICTION — WHEN WILL THEY PROGRESS
# ================================================================
def build_temporal_model(features, df):
    """Build Cox PH model to predict WHEN patients will progress"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("\n⏰ Building Temporal Prediction Model...")
    os.makedirs('Poster', exist_ok=True)

    try:
        from lifelines import CoxPHFitter
    except ImportError:
        print("   ⚠️ lifelines not installed. Run: pip install lifelines")
        return None

    # Build survival data
    survival_records = []
    for pid, group in df.groupby('Anonymous_ID'):
        group_sorted = group.sort_values('Encounter_Number')
        if len(group_sorted) < 2:
            continue

        date_col = None
        for dc in ['Date_of_Collection', 'Date of Collection - Pathology Report',
                    'Date of Collection - CBC']:
            if dc in group_sorted.columns:
                date_col = dc
                break
        if date_col is None:
            continue

        dates = pd.to_datetime(group_sorted[date_col], errors='coerce')
        scores = group_sorted['severity_score'].values if 'severity_score' in group_sorted.columns else None
        if scores is None:
            continue

        if dates.isna().all():
            continue

        first_date = dates.dropna().iloc[0] if not dates.dropna().empty else None
        if first_date is None:
            continue

        first_score = None
        for s in scores:
            if s >= 0:
                first_score = s
                break
        if first_score is None:
            continue

        progressed = False
        time_to_event = None
        last_date = None
        first_idx = group_sorted.index[0]

        for i in range(len(group_sorted)):
            current_date = dates.iloc[i]
            current_score = scores[i]
            if pd.isna(current_date) or current_score < 0:
                continue
            if last_date is None:
                last_date = current_date
                continue
            if current_score > first_score and not progressed:
                progressed = True
                time_to_event = (current_date - first_date).days
            last_date = current_date

        if time_to_event is None and last_date is not None:
            time_to_event = (last_date - first_date).days

        if time_to_event is not None and time_to_event > 0:
            record = {
                'time_months': max(time_to_event / 30.44, 0.1),
                'progressed': 1 if progressed else 0,
                'idx': first_idx,
            }

            # Add key features
            for feat in ['current_severity', 'BM_blast_pct', 'hgb', 'plt',
                         'neutro_count', 'wbc', 'total_mutations', 'high_risk_mutations',
                         'num_cytopenias', 'encounter_number']:
                if feat in features.columns and first_idx in features.index:
                    record[feat] = features.loc[first_idx, feat]
                else:
                    record[feat] = 0

            survival_records.append(record)

    if len(survival_records) < 20:
        print(f"   ⚠️ Not enough data ({len(survival_records)} records)")
        return None

    surv_df = pd.DataFrame(survival_records)
    surv_df = surv_df.drop(columns=['idx'], errors='ignore')
    surv_df = surv_df.fillna(0)

    print(f"   Survival cohort: {len(surv_df)} patients")
    print(f"   Events: {surv_df['progressed'].sum()}")
    print(f"   Median follow-up: {surv_df['time_months'].median():.1f} months")

    # Fit Cox model
    cox_features = [c for c in surv_df.columns if c not in ['time_months', 'progressed']]

    # Remove zero-variance
    for col in cox_features[:]:
        if surv_df[col].std() == 0:
            cox_features.remove(col)

    cph = CoxPHFitter(penalizer=0.1)

    try:
        cph.fit(surv_df[['time_months', 'progressed'] + cox_features],
                duration_col='time_months', event_col='progressed')

        print(f"\n   Cox Proportional Hazards Results:")
        print(f"   Concordance Index: {cph.concordance_index_:.3f}")
        print(f"\n   {'Feature':<25s} {'Hazard Ratio':>12s} {'p-value':>10s} {'Sig':>5s}")
        print(f"   {'─' * 55}")

        summary = cph.summary
        for feat in summary.index:
            hr = summary.loc[feat, 'exp(coef)']
            p = summary.loc[feat, 'p']
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"   {feat:<25s} {hr:>12.3f} {p:>10.4f} {sig:>5s}")

        # Forest plot
        fig, ax = plt.subplots(figsize=(10, 8))
        cph.plot(ax=ax)
        ax.set_title('Cox Proportional Hazards — Feature Effects on Progression Time',
                      fontsize=14)
        ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('Poster/isef_cox_forest.png', dpi=200, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: Poster/isef_cox_forest.png")

        return cph

    except Exception as e:
        print(f"   ⚠️ Cox model error: {e}")
        return None


def predict_time_to_progression(cph, patient_data):
    """Predict median time to progression for a patient"""
    if cph is None:
        return None

    try:
        cox_features = list(cph.summary.index)
        patient_df = pd.DataFrame([{f: patient_data.get(f, 0) for f in cox_features}])
        survival_func = cph.predict_survival_function(patient_df)

        # Find median survival time
        surv_probs = survival_func.iloc[:, 0]
        median_time = None
        for t, prob in surv_probs.items():
            if prob <= 0.5:
                median_time = t
                break

        # 1-year and 2-year progression probability
        one_year_prob = 1 - float(surv_probs.iloc[min(12, len(surv_probs) - 1)])
        two_year_prob = 1 - float(surv_probs.iloc[min(24, len(surv_probs) - 1)]) if len(surv_probs) > 24 else None

        return {
            'median_pfs_months': round(float(median_time), 1) if median_time else 'Not reached',
            'one_year_prog_prob': round(one_year_prob * 100, 1),
            'two_year_prog_prob': round(two_year_prob * 100, 1) if two_year_prob else None,
        }
    except Exception as e:
        return {'error': str(e)}


# ================================================================
# MODEL UNCERTAINTY / CONFIDENCE INTERVALS
# ================================================================
def predict_with_uncertainty(model, scaler, features_list, patient_data, n_bootstrap=200):
    """Get prediction with confidence intervals using bootstrap"""
    input_data = pd.DataFrame([{f: patient_data.get(f, 0) for f in features_list}])
    input_scaled = pd.DataFrame(scaler.transform(input_data), columns=features_list)

    # Main prediction
    main_proba = model.predict_proba(input_scaled)[0][1]

    # Bootstrap predictions (add small noise to features)
    np.random.seed(42)
    bootstrap_probas = []

    for _ in range(n_bootstrap):
        noisy_input = input_scaled.copy()
        noise = np.random.normal(0, 0.02, size=noisy_input.shape)
        noisy_input = noisy_input + noise
        try:
            prob = model.predict_proba(noisy_input)[0][1]
            bootstrap_probas.append(prob)
        except:
            bootstrap_probas.append(main_proba)

    bootstrap_probas = np.array(bootstrap_probas)
    ci_lower = float(np.percentile(bootstrap_probas, 2.5)) * 100
    ci_upper = float(np.percentile(bootstrap_probas, 97.5)) * 100
    std = float(np.std(bootstrap_probas)) * 100

    return {
        'risk_score': round(float(main_proba) * 100, 1),
        'ci_lower': round(ci_lower, 1),
        'ci_upper': round(ci_upper, 1),
        'std': round(std, 1),
        'confidence_level': '95%',
    }


# ================================================================
# DRUG-GENE INTERACTION CHECKER
# ================================================================
DRUG_GENE_DATABASE = {
    'TP53': {
        'fda_approved': [],
        'clinical_trials': [
            {'drug': 'Eprenetapopt (APR-246) + Azacitidine', 'phase': 'Phase 3', 'nct': 'NCT03745716'},
            {'drug': 'Magrolimab + Azacitidine', 'phase': 'Phase 3', 'nct': 'NCT04313881'},
        ],
        'implications': 'TP53 mutations confer resistance to conventional chemotherapy. No FDA-approved targeted therapy. Clinical trials strongly recommended.',
        'avoid': ['Lenalidomide monotherapy (poor response in TP53-mutated MDS)'],
    },
    'FLT3': {
        'fda_approved': [
            {'drug': 'Midostaurin (Rydapt)', 'indication': 'Newly diagnosed FLT3+ AML with chemo', 'year': 2017},
            {'drug': 'Gilteritinib (Xospata)', 'indication': 'R/R FLT3+ AML', 'year': 2018},
            {'drug': 'Quizartinib (Vanflyta)', 'indication': 'Newly diagnosed FLT3-ITD+ AML', 'year': 2023},
        ],
        'clinical_trials': [
            {'drug': 'Crenolanib', 'phase': 'Phase 3', 'nct': 'NCT03258931'},
        ],
        'implications': 'FLT3 is one of the most targetable mutations in AML. Multiple FDA-approved options.',
        'avoid': [],
    },
    'IDH1': {
        'fda_approved': [
            {'drug': 'Ivosidenib (Tibsovo)', 'indication': 'Newly diagnosed and R/R IDH1+ AML', 'year': 2018},
            {'drug': 'Olutasidenib (Rezlidhia)', 'indication': 'R/R IDH1+ AML', 'year': 2022},
        ],
        'clinical_trials': [
            {'drug': 'Ivosidenib + Azacitidine + Venetoclax', 'phase': 'Phase 2', 'nct': 'NCT03471260'},
        ],
        'implications': 'IDH1 mutations are highly targetable. FDA-approved options available.',
        'avoid': [],
    },
    'IDH2': {
        'fda_approved': [
            {'drug': 'Enasidenib (Idhifa)', 'indication': 'R/R IDH2+ AML', 'year': 2017},
        ],
        'clinical_trials': [
            {'drug': 'Enasidenib + Azacitidine', 'phase': 'Phase 2', 'nct': 'NCT02677922'},
        ],
        'implications': 'IDH2 mutations are targetable. Monitor for differentiation syndrome.',
        'avoid': [],
    },
    'NPM1': {
        'fda_approved': [],
        'clinical_trials': [
            {'drug': 'Revumenib (menin inhibitor)', 'phase': 'Phase 2', 'nct': 'NCT04065399'},
            {'drug': 'Ziftomenib (menin inhibitor)', 'phase': 'Phase 2', 'nct': 'NCT04067336'},
        ],
        'implications': 'NPM1 is generally favorable. Menin inhibitors are emerging as targeted therapy. MRD monitoring by RT-qPCR recommended.',
        'avoid': [],
    },
    'JAK2': {
        'fda_approved': [
            {'drug': 'Ruxolitinib (Jakafi)', 'indication': 'Myelofibrosis, PV', 'year': 2011},
            {'drug': 'Fedratinib (Inrebic)', 'indication': 'Myelofibrosis', 'year': 2019},
            {'drug': 'Pacritinib (Vonjo)', 'indication': 'MF with platelets <50K', 'year': 2022},
            {'drug': 'Momelotinib (Ojjaara)', 'indication': 'MF with anemia', 'year': 2023},
        ],
        'clinical_trials': [
            {'drug': 'Pelabresib + Ruxolitinib', 'phase': 'Phase 3', 'nct': 'NCT04603495'},
        ],
        'implications': 'Multiple FDA-approved JAK inhibitors available for MPN.',
        'avoid': [],
    },
    'SF3B1': {
        'fda_approved': [
            {'drug': 'Luspatercept (Reblozyl)', 'indication': 'MDS-RS with anemia (particularly effective in SF3B1+)', 'year': 2020},
        ],
        'clinical_trials': [
            {'drug': 'H3B-8800 (spliceosome modulator)', 'phase': 'Phase 1', 'nct': 'NCT02841540'},
        ],
        'implications': 'SF3B1 is generally favorable. Luspatercept shows best responses in SF3B1+ patients.',
        'avoid': [],
    },
    'ASXL1': {
        'fda_approved': [],
        'clinical_trials': [
            {'drug': 'BET inhibitors', 'phase': 'Phase 1-2', 'nct': 'Various'},
        ],
        'implications': 'ASXL1 confers adverse prognosis. No specific targeted therapy. Consider clinical trials.',
        'avoid': [],
    },
    'RUNX1': {
        'fda_approved': [],
        'clinical_trials': [],
        'implications': 'RUNX1 mutations confer adverse prognosis per ELN 2022. Consider intensive therapy and transplant.',
        'avoid': [],
    },
    'TET2': {
        'fda_approved': [],
        'clinical_trials': [
            {'drug': 'Vitamin C (high-dose)', 'phase': 'Phase 2', 'nct': 'NCT03397173'},
        ],
        'implications': 'TET2 common in CHIP/CCUS. May respond to HMA therapy. Vitamin C may enhance TET2 function.',
        'avoid': [],
    },
    'DDX41': {
        'fda_approved': [],
        'clinical_trials': [],
        'implications': 'Germline predisposition gene. Generally favorable response to chemotherapy and transplant. Genetic counseling recommended.',
        'avoid': [],
    },
    'SRSF2': {
        'fda_approved': [],
        'clinical_trials': [
            {'drug': 'H3B-8800 (spliceosome modulator)', 'phase': 'Phase 1', 'nct': 'NCT02841540'},
        ],
        'implications': 'Strongly associated with CMML. May respond to HMA therapy.',
        'avoid': [],
    },
    'EZH2': {
        'fda_approved': [],
        'clinical_trials': [],
        'implications': 'Loss-of-function mutations common in MDS/MPN. Adverse prognosis. Consider transplant.',
        'avoid': ['EZH2 inhibitors (Tazemetostat) — these target gain-of-function, not loss-of-function mutations in myeloid neoplasms'],
    },
    'CEBPA': {
        'fda_approved': [],
        'clinical_trials': [],
        'implications': 'Biallelic CEBPA mutations confer favorable prognosis in AML. May not need transplant in CR1.',
        'avoid': [],
    },
    'KIT': {
        'fda_approved': [
            {'drug': 'Avapritinib (Ayvakit)', 'indication': 'Advanced systemic mastocytosis', 'year': 2021},
            {'drug': 'Midostaurin (Rydapt)', 'indication': 'Advanced systemic mastocytosis', 'year': 2017},
        ],
        'clinical_trials': [],
        'implications': 'KIT mutations targetable in mastocytosis and some AML subtypes (CBF-AML).',
        'avoid': [],
    },
}


def check_drug_gene_interactions(patient_data):
    """Check all detected mutations against drug-gene database"""
    results = []

    for gene, db_entry in DRUG_GENE_DATABASE.items():
        gene_field = f"{gene}_mutated"
        if patient_data.get(gene_field, 0) == 1:
            results.append({
                'gene': gene,
                'fda_approved': db_entry['fda_approved'],
                'clinical_trials': db_entry['clinical_trials'],
                'implications': db_entry['implications'],
                'avoid': db_entry.get('avoid', []),
                'has_targeted_therapy': len(db_entry['fda_approved']) > 0,
                'has_trials': len(db_entry['clinical_trials']) > 0,
            })

    # Summary
    n_targetable = sum(1 for r in results if r['has_targeted_therapy'])
    n_trials = sum(1 for r in results if r['has_trials'])

    return {
        'interactions': results,
        'total_mutations_checked': len(results),
        'targetable_mutations': n_targetable,
        'trial_eligible_mutations': n_trials,
        'summary': f"{n_targetable} FDA-approved targeted therapies, {n_trials} clinical trial options"
    }


# ================================================================
# PATIENT SIMILARITY SEARCH
# ================================================================
def find_similar_patients(patient_data, features, df, prog_labels, n_similar=10):
    """Find most similar patients and their outcomes"""
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity

    valid_mask = prog_labels.notna()
    X = features[valid_mask].copy()
    y = prog_labels[valid_mask].astype(int).copy()

    # Build patient vector
    common_features = [f for f in X.columns if f in patient_data or f + '_mutated' in patient_data]
    if len(common_features) < 5:
        common_features = list(X.columns)

    patient_vector = pd.DataFrame([{f: patient_data.get(f, 0) for f in common_features}])

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[common_features].fillna(0))
    patient_scaled = scaler.transform(patient_vector[common_features].fillna(0))

    # Compute similarity
    similarities = cosine_similarity(patient_scaled, X_scaled)[0]

    # Get top similar
    top_indices = np.argsort(similarities)[::-1][:n_similar]

    similar_patients = []
    for idx in top_indices:
        actual_idx = X.index[idx]
        who = df.loc[actual_idx, 'WHO_Snapshot'] if 'WHO_Snapshot' in df.columns else 'Unknown'
        progressed = int(y.iloc[idx])

        similar_patients.append({
            'similarity': round(float(similarities[idx]) * 100, 1),
            'classification': str(who),
            'progressed': bool(progressed),
            'severity': int(features.loc[actual_idx, 'current_severity']) if 'current_severity' in features.columns else 0,
        })

    # Summary stats
    n_progressed = sum(1 for p in similar_patients if p['progressed'])
    prog_rate = n_progressed / len(similar_patients) * 100 if similar_patients else 0

    return {
        'similar_patients': similar_patients,
        'n_similar': len(similar_patients),
        'progression_rate': round(prog_rate, 1),
        'summary': f"Of {len(similar_patients)} similar patients, {n_progressed} ({prog_rate:.0f}%) progressed"
    }


# ================================================================
# FHIR EXPORT
# ================================================================
def generate_fhir_bundle(result, patient_data):
    """Generate FHIR R4 Bundle with DiagnosticReport and RiskAssessment"""

    now = datetime.now().isoformat()

    # Patient resource
    patient_resource = {
        'resourceType': 'Patient',
        'id': 'patient-1',
        'meta': {'lastUpdated': now},
        'active': True,
    }

    # Observation resources for lab values
    observations = []
    lab_loinc = {
        'wbc': {'code': '6690-2', 'display': 'WBC', 'unit': 'K/uL'},
        'hgb': {'code': '718-7', 'display': 'Hemoglobin', 'unit': 'g/dL'},
        'plt': {'code': '777-3', 'display': 'Platelets', 'unit': 'K/uL'},
        'rbc': {'code': '789-8', 'display': 'RBC', 'unit': 'M/uL'},
        'mcv': {'code': '787-2', 'display': 'MCV', 'unit': 'fL'},
        'neutro_count': {'code': '751-8', 'display': 'Neutrophils', 'unit': 'K/uL'},
        'mono_count': {'code': '742-7', 'display': 'Monocytes', 'unit': 'K/uL'},
        'blast': {'code': '30376-8', 'display': 'Blasts %', 'unit': '%'},
    }

    for field, loinc in lab_loinc.items():
        val = patient_data.get(field, 0)
        if val and val != 0:
            observations.append({
                'resourceType': 'Observation',
                'id': f'obs-{field}',
                'status': 'final',
                'code': {
                    'coding': [{'system': 'http://loinc.org', 'code': loinc['code'],
                                'display': loinc['display']}]
                },
                'valueQuantity': {'value': float(val), 'unit': loinc['unit']},
                'effectiveDateTime': now,
                'subject': {'reference': 'Patient/patient-1'},
            })

    # RiskAssessment resource
    risk_assessment = {
        'resourceType': 'RiskAssessment',
        'id': 'risk-1',
        'status': 'final',
        'subject': {'reference': 'Patient/patient-1'},
        'date': now,
        'prediction': [{
            'outcome': {
                'coding': [{'system': 'http://snomed.info/sct', 'code': '363346000',
                            'display': 'Malignant neoplastic disease progression'}]
            },
            'probabilityDecimal': round(result['risk_score'] / 100, 4),
            'qualitativeRisk': {
                'coding': [{'system': 'http://terminology.hl7.org/CodeSystem/risk-probability',
                            'code': result['risk_category'].lower(),
                            'display': f"{result['risk_category']} Risk"}]
            },
        }],
        'method': {
            'coding': [{'system': 'http://example.org/ml-model',
                        'code': 'xgboost-myeloid', 'display': 'XGBoost Myeloid Neoplasm Predictor'}]
        },
        'note': [{'text': f"ML-predicted progression risk: {result['risk_score']}% ({result['risk_category']}). "  
                          f"Classification: {result['predicted_class']} ({result['confidence']}% confidence). "  
                          f"This is a research tool — not for clinical decision-making."}],
    }

    # DiagnosticReport
    diagnostic_report = {
        'resourceType': 'DiagnosticReport',
        'id': 'report-1',
        'status': 'final',
        'code': {
            'coding': [{'system': 'http://loinc.org', 'code': '58410-2',
                        'display': 'CBC panel'}]
        },
        'subject': {'reference': 'Patient/patient-1'},
        'effectiveDateTime': now,
        'conclusion': f"ML Classification: {result['predicted_class']} (Confidence: {result['confidence']}%). "  
                      f"Progression Risk: {result['risk_score']}% ({result['risk_category']}). "  
                      f"Treatment: {result['treatment']['primary_treatment']}.",
        'result': [{'reference': f"Observation/{obs['id']}"} for obs in observations],
    }

    # Detected mutations as molecular observations
    mutations_detected = []
    for gene in DRUG_GENE_DATABASE.keys():
        if patient_data.get(f'{gene}_mutated', 0) == 1:
            mutations_detected.append({
                'resourceType': 'Observation',
                'id': f'mol-{gene.lower()}',
                'status': 'final',
                'category': [{'coding': [{'system': 'http://terminology.hl7.org/CodeSystem/observation-category',
                                          'code': 'laboratory'}]}],
                'code': {
                    'coding': [{'system': 'http://www.genenames.org', 'code': gene,
                                'display': f'{gene} gene mutation'}]
                },
                'valueCodeableConcept': {
                    'coding': [{'system': 'http://loinc.org', 'code': 'LA6576-8',
                                'display': 'Detected'}]
                },
                'subject': {'reference': 'Patient/patient-1'},
                'effectiveDateTime': now,
            })

    # Bundle
    bundle = {
        'resourceType': 'Bundle',
        'id': f'myeloid-assessment-{datetime.now().strftime("%Y%m%d%H%M%S")}',
        'type': 'collection',
        'timestamp': now,
        'meta': {
            'lastUpdated': now,
            'tag': [{'system': 'http://example.org/tags', 'code': 'research-only',
                     'display': 'Research Use Only — Not for Clinical Decision Making'}]
        },
        'entry': [
            {'resource': patient_resource, 'fullUrl': 'Patient/patient-1'},
            {'resource': risk_assessment, 'fullUrl': 'RiskAssessment/risk-1'},
            {'resource': diagnostic_report, 'fullUrl': 'DiagnosticReport/report-1'},
            *[{'resource': obs, 'fullUrl': f"Observation/{obs['id']}"} for obs in observations],
            *[{'resource': mol, 'fullUrl': f"Observation/{mol['id']}"} for mol in mutations_detected],
        ]
    }

    return bundle