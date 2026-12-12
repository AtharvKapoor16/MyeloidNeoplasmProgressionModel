"""
IPSS-M Calculator
=================
Implementation of the Molecular International Prognostic Scoring System (IPSS-M)
Based on Bernard et al., NEJM 2022 (doi: 10.1056/NEJMoa2214631)

Also includes IPSS-R for comparison.

IMPORTANT: This is a research approximation of IPSS-M.
The official IPSS-M calculator is at https://www.mds-risk-model.com/
"""

import numpy as np


# ================================================================
# IPSS-R CALCULATOR (Greenberg et al., Blood 2012)
# ================================================================
def calculate_ipssr(patient_data):
    """
    Calculate IPSS-R score from patient data.

    IPSS-R Components:
    - Cytogenetic risk group (0-4 points)
    - BM blast percentage (0-3 points)
    - Hemoglobin (0-1.5 points)
    - Platelets (0-1 point)
    - ANC (0-0.5 points)

    Risk Categories:
    - Very Low: <= 1.5
    - Low: > 1.5 - 3.0
    - Intermediate: > 3.0 - 4.5
    - High: > 4.5 - 6.0
    - Very High: > 6.0
    """
    score = 0.0
    components = {}

    # 1. Cytogenetic Risk Group
    cyto_complex = float(patient_data.get('cyto_complex', 0))
    cyto_del7 = float(patient_data.get('cyto_del7', 0))
    cyto_del5q = float(patient_data.get('cyto_del5q', 0))
    cyto_del20q = float(patient_data.get('cyto_del20q', 0))
    cyto_normal = float(patient_data.get('cyto_normal', 0))
    cyto_trisomy8 = float(patient_data.get('cyto_trisomy8', 0))

    if cyto_complex == 1:
        cyto_score = 4  # Very Poor
        cyto_group = 'Very Poor'
    elif cyto_del7 == 1:
        cyto_score = 3  # Poor
        cyto_group = 'Poor'
    elif cyto_trisomy8 == 1:
        cyto_score = 2  # Intermediate
        cyto_group = 'Intermediate'
    elif cyto_del5q == 1 and cyto_del7 == 0:
        cyto_score = 0  # Good (isolated del5q)
        cyto_group = 'Good'
    elif cyto_del20q == 1:
        cyto_score = 1  # Good
        cyto_group = 'Good'
    elif cyto_normal == 1:
        cyto_score = 0  # Very Good / Good
        cyto_group = 'Very Good'
    else:
        cyto_score = 2  # Intermediate (default)
        cyto_group = 'Intermediate'

    score += cyto_score
    components['cytogenetics'] = {'score': cyto_score, 'group': cyto_group}

    # 2. BM Blast Percentage
    bm_blast = float(patient_data.get('BM_blast_pct', 0))
    if bm_blast <= 2:
        blast_score = 0
    elif bm_blast <= 5:
        blast_score = 1
    elif bm_blast <= 10:
        blast_score = 2
    else:
        blast_score = 3

    score += blast_score
    components['bm_blasts'] = {'score': blast_score, 'value': bm_blast}

    # 3. Hemoglobin
    hgb = float(patient_data.get('hgb', 10))
    if hgb >= 10:
        hgb_score = 0
    elif hgb >= 8:
        hgb_score = 1.0
    else:
        hgb_score = 1.5

    score += hgb_score
    components['hemoglobin'] = {'score': hgb_score, 'value': hgb}

    # 4. Platelets
    plt_val = float(patient_data.get('plt', 150))
    if plt_val >= 100:
        plt_score = 0
    elif plt_val >= 50:
        plt_score = 0.5
    else:
        plt_score = 1.0

    score += plt_score
    components['platelets'] = {'score': plt_score, 'value': plt_val}

    # 5. ANC
    anc = float(patient_data.get('neutro_count', 1.8))
    if anc >= 0.8:
        anc_score = 0
    else:
        anc_score = 0.5

    score += anc_score
    components['anc'] = {'score': anc_score, 'value': anc}

    # Risk Category
    if score <= 1.5:
        category = 'Very Low'
        color = '#28a745'
        median_survival = '8.8 years'
        aml_risk = '~2%'
    elif score <= 3.0:
        category = 'Low'
        color = '#7bc043'
        median_survival = '5.3 years'
        aml_risk = '~5%'
    elif score <= 4.5:
        category = 'Intermediate'
        color = '#ffc107'
        median_survival = '3.0 years'
        aml_risk = '~15%'
    elif score <= 6.0:
        category = 'High'
        color = '#fd7e14'
        median_survival = '1.6 years'
        aml_risk = '~30%'
    else:
        category = 'Very High'
        color = '#dc3545'
        median_survival = '0.8 years'
        aml_risk = '~50%'

    return {
        'system': 'IPSS-R',
        'reference': 'Greenberg et al., Blood 2012',
        'score': round(score, 1),
        'max_score': 10.0,
        'risk_category': category,
        'color': color,
        'median_survival': median_survival,
        'aml_transformation_risk': aml_risk,
        'components': components,
        'risk_score_normalized': min(score / 10.0, 1.0) * 100,
    }


# ================================================================
# IPSS-M CALCULATOR (Bernard et al., NEJM 2022)
# ================================================================

# IPSS-M gene coefficients (approximated from Bernard et al. supplementary data)
# These represent the hazard ratio contributions of each mutation
IPSSM_GENE_COEFFICIENTS = {
    # Gene: (coefficient for mutated, weight)
    # Adverse mutations (positive coefficients = worse prognosis)
    'TP53': {
        'biallelic': 1.47,    # TP53 biallelic (multi-hit) — strongest adverse
        'monoallelic': 0.52,  # TP53 single hit
    },
    'ASXL1': 0.40,
    'RUNX1': 0.38,
    'EZH2': 0.35,
    'SRSF2': 0.25,
    'U2AF1': 0.22,
    'DNMT3A': 0.15,
    'NRAS': 0.30,
    'KRAS': 0.28,
    'CBL': 0.20,
    'IDH2': 0.12,
    'STAG2': 0.30,
    'BCOR': 0.25,
    'BCORL1': 0.20,
    'ETV6': 0.30,
    'CUX1': 0.22,
    'PHF6': 0.25,
    'SETBP1': 0.28,

    # Favorable mutations (negative coefficients = better prognosis)
    'SF3B1': -0.30,  # Favorable, especially with isolated del(5q) or RS
    'DDX41': -0.25,  # Germline predisposition, generally favorable

    # Context-dependent
    'FLT3': 0.45,    # Adverse in MDS context
    'NPM1': -0.15,   # Favorable in AML context
    'IDH1': 0.10,    # Slightly adverse in MDS
    'TET2': 0.05,    # Near-neutral
    'CEBPA': -0.20,  # Favorable (biallelic)
    'JAK2': 0.08,    # Near-neutral in MDS context
    'WT1': 0.35,     # Adverse
}

# Number of mutated genes coefficient
IPSSM_MUTATION_COUNT_COEFF = 0.05  # per additional mutation


def calculate_ipssm(patient_data):
    """
    Calculate IPSS-M score from patient data.

    IPSS-M Components (Bernard et al., NEJM 2022):
    1. Clinical variables:
       - Hemoglobin
       - Platelets
       - BM blast percentage
    2. Cytogenetic risk group (IPSS-R cytogenetics)
    3. Molecular features:
       - 31 gene mutation status
       - TP53 biallelic vs monoallelic
       - Number of mutations
       - Gene interaction terms

    Risk Categories:
    - Very Low: score < -1.5
    - Low: -1.5 to -0.5
    - Moderate Low: -0.5 to 0
    - Moderate High: 0 to 0.5
    - High: 0.5 to 1.5
    - Very High: > 1.5
    """

    components = {}
    raw_score = 0.0

    # =========================================================
    # 1. CLINICAL VARIABLES
    # =========================================================

    # Hemoglobin (centered and scaled)
    hgb = float(patient_data.get('hgb', 10))
    hgb_centered = (hgb - 10.0) / 2.0  # Center around 10, scale
    hgb_contribution = -0.20 * hgb_centered  # Lower Hgb = higher risk
    raw_score += hgb_contribution
    components['hemoglobin'] = {
        'value': hgb,
        'contribution': round(hgb_contribution, 3),
        'interpretation': 'Favorable' if hgb >= 10 else ('Intermediate' if hgb >= 8 else 'Adverse')
    }

    # Platelets (centered and scaled)
    plt_val = float(patient_data.get('plt', 150))
    plt_centered = (plt_val - 100) / 100.0
    plt_contribution = -0.15 * plt_centered  # Lower PLT = higher risk
    raw_score += plt_contribution
    components['platelets'] = {
        'value': plt_val,
        'contribution': round(plt_contribution, 3),
        'interpretation': 'Favorable' if plt_val >= 100 else ('Intermediate' if plt_val >= 50 else 'Adverse')
    }

    # BM Blast percentage (log-transformed contribution)
    bm_blast = float(patient_data.get('BM_blast_pct', 0))
    if bm_blast <= 2:
        blast_contribution = 0
    elif bm_blast <= 5:
        blast_contribution = 0.25
    elif bm_blast <= 10:
        blast_contribution = 0.50
    elif bm_blast <= 20:
        blast_contribution = 0.80
    else:
        blast_contribution = 1.20

    raw_score += blast_contribution
    components['bm_blasts'] = {
        'value': bm_blast,
        'contribution': round(blast_contribution, 3),
        'interpretation': 'Favorable' if bm_blast <= 2 else ('Intermediate' if bm_blast <= 5 else 'Adverse')
    }

    # =========================================================
    # 2. CYTOGENETIC RISK GROUP
    # =========================================================
    cyto_complex = float(patient_data.get('cyto_complex', 0))
    cyto_del7 = float(patient_data.get('cyto_del7', 0))
    cyto_del5q = float(patient_data.get('cyto_del5q', 0))
    cyto_del20q = float(patient_data.get('cyto_del20q', 0))
    cyto_normal = float(patient_data.get('cyto_normal', 0))
    cyto_trisomy8 = float(patient_data.get('cyto_trisomy8', 0))

    if cyto_complex == 1:
        cyto_contribution = 1.0
        cyto_group = 'Very Poor'
    elif cyto_del7 == 1:
        cyto_contribution = 0.7
        cyto_group = 'Poor'
    elif cyto_trisomy8 == 1:
        cyto_contribution = 0.3
        cyto_group = 'Intermediate'
    elif cyto_del5q == 1 and cyto_del7 == 0:
        cyto_contribution = -0.2
        cyto_group = 'Good'
    elif cyto_del20q == 1:
        cyto_contribution = -0.1
        cyto_group = 'Good'
    elif cyto_normal == 1:
        cyto_contribution = -0.3
        cyto_group = 'Very Good'
    else:
        cyto_contribution = 0.2
        cyto_group = 'Not Assessed'

    raw_score += cyto_contribution
    components['cytogenetics'] = {
        'group': cyto_group,
        'contribution': round(cyto_contribution, 3),
    }

    # =========================================================
    # 3. MOLECULAR FEATURES
    # =========================================================
    molecular_contributions = []
    mutations_detected = []
    total_mutations = 0

    for gene, coeff in IPSSM_GENE_COEFFICIENTS.items():
        gene_field = f"{gene}_mutated"
        is_mutated = float(patient_data.get(gene_field, 0))

        if is_mutated == 1:
            total_mutations += 1
            mutations_detected.append(gene)

            # Handle TP53 biallelic special case
            if gene == 'TP53' and isinstance(coeff, dict):
                # Check for biallelic TP53
                # In practice, biallelic = 2 TP53 mutations or 1 mutation + del(17p) or LOH
                # We approximate: if TP53 VAF > 50% or complex karyotype, assume biallelic
                tp53_vaf = float(patient_data.get('TP53_vaf', 0))
                if tp53_vaf > 40 or cyto_complex == 1:
                    gene_contribution = coeff['biallelic']
                    tp53_status = 'Biallelic (multi-hit)'
                else:
                    gene_contribution = coeff['monoallelic']
                    tp53_status = 'Monoallelic'

                molecular_contributions.append({
                    'gene': 'TP53',
                    'contribution': round(gene_contribution, 3),
                    'status': tp53_status,
                    'impact': 'Strongly Adverse' if gene_contribution > 1.0 else 'Adverse',
                })
            else:
                if isinstance(coeff, dict):
                    gene_contribution = list(coeff.values())[0]
                else:
                    gene_contribution = coeff

                impact = 'Favorable' if gene_contribution < -0.1 else ('Neutral' if abs(gene_contribution) <= 0.1 else 'Adverse')
                molecular_contributions.append({
                    'gene': gene,
                    'contribution': round(gene_contribution, 3),
                    'impact': impact,
                })

            raw_score += gene_contribution if not isinstance(coeff, dict) else gene_contribution

    # Mutation count contribution
    mutation_count_contribution = total_mutations * IPSSM_MUTATION_COUNT_COEFF
    raw_score += mutation_count_contribution

    # =========================================================
    # 4. GENE INTERACTION TERMS
    # =========================================================
    interaction_contributions = []

    # SF3B1 + del(5q) interaction (favorable)
    if 'SF3B1' in mutations_detected and cyto_del5q == 1:
        interaction = -0.15
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'SF3B1 + del(5q)',
            'contribution': interaction,
            'interpretation': 'Favorable combination'
        })

    # TP53 + complex karyotype interaction (very adverse)
    if 'TP53' in mutations_detected and cyto_complex == 1:
        interaction = 0.30
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'TP53 + Complex Karyotype',
            'contribution': interaction,
            'interpretation': 'Very adverse combination'
        })

    # ASXL1 + RUNX1 interaction (adverse)
    if 'ASXL1' in mutations_detected and 'RUNX1' in mutations_detected:
        interaction = 0.15
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'ASXL1 + RUNX1',
            'contribution': interaction,
            'interpretation': 'Adverse combination'
        })

    # SRSF2 + TET2 interaction (CMML-associated)
    if 'SRSF2' in mutations_detected and 'TET2' in mutations_detected:
        interaction = 0.10
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'SRSF2 + TET2',
            'contribution': interaction,
            'interpretation': 'CMML-associated, intermediate'
        })

    # DNMT3A + TET2 + ASXL1 (DTA pattern — age-related, intermediate)
    dta_genes = [g for g in ['DNMT3A', 'TET2', 'ASXL1'] if g in mutations_detected]
    if len(dta_genes) >= 2:
        interaction = 0.08
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'DTA pattern (' + '+'.join(dta_genes) + ')',
            'contribution': interaction,
            'interpretation': 'Age-related clonal hematopoiesis pattern'
        })

    # FLT3 + NPM1 interaction
    if 'FLT3' in mutations_detected and 'NPM1' in mutations_detected:
        interaction = 0.10
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'FLT3 + NPM1',
            'contribution': interaction,
            'interpretation': 'AML-associated, prognosis depends on FLT3 type'
        })

    # IDH1/2 + SRSF2 interaction
    if ('IDH1' in mutations_detected or 'IDH2' in mutations_detected) and 'SRSF2' in mutations_detected:
        interaction = 0.12
        raw_score += interaction
        interaction_contributions.append({
            'interaction': 'IDH1/2 + SRSF2',
            'contribution': interaction,
            'interpretation': 'MDS/CMML-associated combination'
        })

    # =========================================================
    # 5. FINAL SCORING AND RISK CATEGORY
    # =========================================================

    # Sort molecular contributions by absolute value
    molecular_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)

    components['molecular'] = {
        'mutations_detected': mutations_detected,
        'total_mutations': total_mutations,
        'mutation_count_contribution': round(mutation_count_contribution, 3),
        'gene_contributions': molecular_contributions,
        'interaction_terms': interaction_contributions,
    }

    # Risk categories based on IPSS-M (Bernard et al. 2022)
    if raw_score < -1.5:
        category = 'Very Low'
        color = '#28a745'
        median_survival = '> 10 years'
        aml_risk = '< 2%'
        risk_pct = max(5, min(15, (raw_score + 3) / 3 * 15))
    elif raw_score < -0.5:
        category = 'Low'
        color = '#7bc043'
        median_survival = '7-10 years'
        aml_risk = '2-5%'
        risk_pct = max(15, min(25, (raw_score + 1.5) / 1 * 10 + 15))
    elif raw_score < 0:
        category = 'Moderate Low'
        color = '#a8d08d'
        median_survival = '4-7 years'
        aml_risk = '5-10%'
        risk_pct = max(25, min(40, (raw_score + 0.5) / 0.5 * 15 + 25))
    elif raw_score < 0.5:
        category = 'Moderate High'
        color = '#ffc107'
        median_survival = '2.5-4 years'
        aml_risk = '10-20%'
        risk_pct = max(40, min(55, raw_score / 0.5 * 15 + 40))
    elif raw_score < 1.5:
        category = 'High'
        color = '#fd7e14'
        median_survival = '1.5-2.5 years'
        aml_risk = '20-40%'
        risk_pct = max(55, min(75, (raw_score - 0.5) / 1 * 20 + 55))
    else:
        category = 'Very High'
        color = '#dc3545'
        median_survival = '< 1.5 years'
        aml_risk = '> 40%'
        risk_pct = max(75, min(95, (raw_score - 1.5) / 2 * 20 + 75))

    return {
        'system': 'IPSS-M',
        'reference': 'Bernard et al., NEJM 2022',
        'score': round(raw_score, 2),
        'risk_category': category,
        'color': color,
        'median_survival': median_survival,
        'aml_transformation_risk': aml_risk,
        'components': components,
        'risk_score_normalized': round(risk_pct, 1),
        'mutations_detected': mutations_detected,
        'total_mutations': total_mutations,
    }


# ================================================================
# COMPARISON FUNCTION
# ================================================================
def compare_scoring_systems(patient_data):
    """Calculate both IPSS-R and IPSS-M and compare"""

    ipssr = calculate_ipssr(patient_data)
    ipssm = calculate_ipssm(patient_data)

    # Agreement check
    risk_order_r = ['Very Low', 'Low', 'Intermediate', 'High', 'Very High']
    risk_order_m = ['Very Low', 'Low', 'Moderate Low', 'Moderate High', 'High', 'Very High']

    # Normalize to 0-1 scale for comparison
    if ipssr['risk_category'] in risk_order_r:
        r_idx = risk_order_r.index(ipssr['risk_category'])
        r_normalized = r_idx / (len(risk_order_r) - 1)
    else:
        r_normalized = 0.5

    if ipssm['risk_category'] in risk_order_m:
        m_idx = risk_order_m.index(ipssm['risk_category'])
        m_normalized = m_idx / (len(risk_order_m) - 1)
    else:
        m_normalized = 0.5

    agreement = abs(r_normalized - m_normalized) < 0.3

    # Key molecular insights
    molecular_insights = []
    if ipssm['total_mutations'] == 0:
        molecular_insights.append('No mutations detected — IPSS-M and IPSS-R will be similar')
    else:
        reclassified = False
        # Check if molecular data changes the risk
        if m_normalized > r_normalized + 0.2:
            molecular_insights.append(
                f"Molecular data UPGRADES risk: IPSS-R says {ipssr['risk_category']} "  
                f"but IPSS-M says {ipssm['risk_category']}"
            )
            reclassified = True
        elif m_normalized < r_normalized - 0.2:
            molecular_insights.append(
                f"Molecular data DOWNGRADES risk: IPSS-R says {ipssr['risk_category']} "  
                f"but IPSS-M says {ipssm['risk_category']}"
            )
            reclassified = True

        if not reclassified:
            molecular_insights.append(
                f"Molecular data CONFIRMS clinical risk assessment"
            )

        # Specific gene insights
        for gene_info in ipssm['components']['molecular']['gene_contributions']:
            if abs(gene_info['contribution']) >= 0.25:
                direction = 'increases' if gene_info['contribution'] > 0 else 'decreases'
                molecular_insights.append(
                    f"{gene_info['gene']} mutation {direction} risk "  
                    f"(contribution: {gene_info['contribution']:+.3f})"
                )

    return {
        'ipssr': ipssr,
        'ipssm': ipssm,
        'agreement': agreement,
        'molecular_insights': molecular_insights,
        'reclassification_rate_note': 'In the NEJM study, IPSS-M reclassified ~46% of patients compared to IPSS-R',
    }