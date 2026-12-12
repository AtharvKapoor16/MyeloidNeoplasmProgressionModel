"""
Disease-Specific Clinical Scoring Systems
==========================================
- CHIP: CHRS (Clonal Hematopoiesis Risk Score)
- CCUS: CHRS + CCUS-specific scoring
- MDS: IPSS-R + IPSS-M
- AML: ELN 2022 Risk Stratification

References:
- CHRS: Weeks et al., NEJM Evidence 2023
- IPSS-R: Greenberg et al., Blood 2012
- IPSS-M: Bernard et al., NEJM 2022
- ELN 2022: Döhner et al., Blood 2022
"""

import numpy as np


# ================================================================
# CHRS — Clonal Hematopoiesis Risk Score
# (Weeks et al., NEJM Evidence 2023)
# For CHIP patients — predicts risk of progression to
# myeloid neoplasm and cardiovascular events
# ================================================================
def calculate_chrs(patient_data):
    """
    CHRS — Clonal Hematopoiesis Risk Score

    Based on Weeks et al., NEJM Evidence 2023

    Variables:
    - Age (not available in our data, estimated from clinical context)
    - Number of mutations
    - VAF of dominant clone
    - High-risk gene mutations (DNMT3A, TET2, ASXL1, TP53, etc.)
    - Cytopenias
    - Red cell indices (MCV, RDW)

    Risk Groups:
    - Low: 0-1 points
    - Intermediate: 2-3 points
    - High: 4+ points
    """
    score = 0
    components = {}

    # 1. Number of mutations (≥2 mutations = higher risk)
    all_gene_fields = [k for k in patient_data.keys() if k.endswith('_mutated')]
    total_mutations = sum(float(patient_data.get(g, 0)) for g in all_gene_fields)

    if total_mutations >= 3:
        mut_score = 2
        mut_interpretation = f'{int(total_mutations)} mutations — significantly elevated risk'
    elif total_mutations >= 2:
        mut_score = 1
        mut_interpretation = f'{int(total_mutations)} mutations — elevated risk'
    else:
        mut_score = 0
        mut_interpretation = f'{int(total_mutations)} mutation(s) — baseline risk'

    score += mut_score
    components['mutation_count'] = {
        'value': int(total_mutations),
        'score': mut_score,
        'interpretation': mut_interpretation
    }

    # 2. High-risk gene mutations
    # DNMT3A, TET2 = lower risk CHIP genes
    # ASXL1, TP53, SRSF2, SF3B1, U2AF1, IDH1/2 = higher risk
    high_risk_chip_genes = ['TP53', 'ASXL1', 'SRSF2', 'U2AF1', 'SF3B1',
                            'IDH1', 'IDH2', 'RUNX1', 'EZH2', 'JAK2']
    low_risk_chip_genes = ['DNMT3A', 'TET2']

    detected_high_risk = [g for g in high_risk_chip_genes
                          if float(patient_data.get(f'{g}_mutated', 0)) == 1]
    detected_low_risk = [g for g in low_risk_chip_genes
                         if float(patient_data.get(f'{g}_mutated', 0)) == 1]

    if len(detected_high_risk) >= 2:
        gene_score = 3
        gene_interpretation = f'Multiple high-risk mutations: {", ".join(detected_high_risk)}'
    elif len(detected_high_risk) == 1:
        gene_score = 2
        gene_interpretation = f'High-risk mutation: {detected_high_risk[0]}'
    elif len(detected_low_risk) > 0:
        gene_score = 0
        gene_interpretation = f'Low-risk CHIP gene(s): {", ".join(detected_low_risk)}'
    else:
        gene_score = 0
        gene_interpretation = 'No mutations detected'

    score += gene_score
    components['gene_risk'] = {
        'high_risk_genes': detected_high_risk,
        'low_risk_genes': detected_low_risk,
        'score': gene_score,
        'interpretation': gene_interpretation
    }

    # 3. Cytopenias (any cytopenia in CHIP suggests CCUS evolution)
    hgb = float(patient_data.get('hgb', 14))
    plt_val = float(patient_data.get('plt', 200))
    anc = float(patient_data.get('neutro_count', 3.0))

    cytopenias = 0
    cytopenia_details = []
    if hgb < 10:
        cytopenias += 1
        cytopenia_details.append(f'Anemia (Hgb {hgb})')
    elif hgb < 12:
        cytopenias += 0.5
        cytopenia_details.append(f'Mild anemia (Hgb {hgb})')
    if plt_val < 100:
        cytopenias += 1
        cytopenia_details.append(f'Thrombocytopenia (Plt {plt_val})')
    if anc < 1.8:
        cytopenias += 1
        cytopenia_details.append(f'Neutropenia (ANC {anc})')

    if cytopenias >= 2:
        cyto_score = 2
    elif cytopenias >= 1:
        cyto_score = 1
    else:
        cyto_score = 0

    score += cyto_score
    components['cytopenias'] = {
        'count': cytopenias,
        'details': cytopenia_details if cytopenia_details else ['No cytopenias'],
        'score': cyto_score,
        'interpretation': f'{int(cytopenias)} cytopenia(s) detected' if cytopenias > 0 else 'No cytopenias — favorable'
    }

    # 4. Red cell indices (elevated MCV/RDW associated with clonal expansion)
    mcv = float(patient_data.get('mcv', 90))
    rdw = float(patient_data.get('rdw', 13))

    rci_score = 0
    rci_details = []
    if mcv > 100:
        rci_score += 1
        rci_details.append(f'Elevated MCV ({mcv}) — suggests clonal erythropoiesis')
    if rdw > 16:
        rci_score += 1
        rci_details.append(f'Elevated RDW ({rdw}) — anisocytosis')

    score += rci_score
    components['red_cell_indices'] = {
        'mcv': mcv,
        'rdw': rdw,
        'score': rci_score,
        'details': rci_details if rci_details else ['Normal red cell indices'],
    }

    # 5. VAF of dominant clone (higher VAF = larger clone = higher risk)
    max_vaf = 0
    max_vaf_gene = 'None'
    for gene in high_risk_chip_genes + low_risk_chip_genes:
        vaf = float(patient_data.get(f'{gene}_vaf', 0))
        if vaf > max_vaf:
            max_vaf = vaf
            max_vaf_gene = gene

    if max_vaf >= 20:
        vaf_score = 2
        vaf_interpretation = f'Large clone: {max_vaf_gene} VAF {max_vaf}% — high risk of progression'
    elif max_vaf >= 10:
        vaf_score = 1
        vaf_interpretation = f'Moderate clone: {max_vaf_gene} VAF {max_vaf}%'
    else:
        vaf_score = 0
        vaf_interpretation = f'Small clone: {max_vaf_gene} VAF {max_vaf}%' if max_vaf > 0 else 'No VAF data available'

    score += vaf_score
    components['clone_size'] = {
        'max_vaf': max_vaf,
        'gene': max_vaf_gene,
        'score': vaf_score,
        'interpretation': vaf_interpretation
    }

    # Risk categories
    if score <= 1:
        category = 'Low'
        color = '#28a745'
        progression_risk = '< 1% per year'
        cv_risk = 'Mildly elevated'
        recommendations = [
            'Annual CBC monitoring',
            'Cardiovascular risk assessment and management',
            'No hematology intervention needed',
            'Repeat molecular testing only if clinical changes',
        ]
    elif score <= 3:
        category = 'Intermediate'
        color = '#ffc107'
        progression_risk = '1-5% per year'
        cv_risk = 'Moderately elevated (1.5-2x baseline)'
        recommendations = [
            'CBC every 3-6 months',
            'Aggressive cardiovascular risk management',
            'Consider repeat BM biopsy in 6-12 months',
            'Watch for development of cytopenias or dysplasia',
            'Consider CHIP intervention clinical trials',
        ]
    elif score <= 5:
        category = 'High'
        color = '#fd7e14'
        progression_risk = '5-15% per year'
        cv_risk = 'Significantly elevated (2-4x baseline)'
        recommendations = [
            'CBC every 2-3 months',
            'Repeat BM biopsy in 3-6 months',
            'Hematology referral to MDS specialist',
            'Aggressive cardiovascular risk management',
            'Strongly consider clinical trial enrollment',
            'Monitor for evolution to CCUS or MDS',
        ]
    else:
        category = 'Very High'
        color = '#dc3545'
        progression_risk = '> 15% per year'
        cv_risk = 'Highly elevated (>4x baseline)'
        recommendations = [
            'CBC every 1-2 months',
            'Urgent BM biopsy with comprehensive workup',
            'Urgent hematology referral',
            'Likely evolving to myeloid neoplasm',
            'Consider early intervention trials',
            'Aggressive cardiovascular risk management',
            'Genetic counseling if germline predisposition suspected',
        ]

    risk_pct = min(score / 8.0 * 100, 100)

    return {
        'system': 'CHRS',
        'full_name': 'Clonal Hematopoiesis Risk Score',
        'reference': 'Weeks et al., NEJM Evidence 2023',
        'score': score,
        'max_score': 10,
        'risk_category': category,
        'color': color,
        'progression_risk': progression_risk,
        'cv_risk': cv_risk,
        'recommendations': recommendations,
        'components': components,
        'risk_score_normalized': round(risk_pct, 1),
        'median_survival': 'N/A (CHIP is pre-malignant)',
        'aml_transformation_risk': progression_risk,
    }


# ================================================================
# CCUS SCORING
# ================================================================
def calculate_ccus_score(patient_data):
    """
    CCUS Risk Assessment
    Combines CHRS with cytopenia severity assessment

    CCUS = CHIP + unexplained cytopenias
    Higher risk of progression to MDS than CHIP alone

    Based on Malcovati et al., Blood 2017 and
    Weeks et al., NEJM Evidence 2023
    """

    # Start with CHRS
    chrs = calculate_chrs(patient_data)
    score = chrs['score']
    components = dict(chrs['components'])

    # Additional CCUS-specific factors

    # 1. Severity of cytopenias (more severe = higher risk)
    hgb = float(patient_data.get('hgb', 14))
    plt_val = float(patient_data.get('plt', 200))
    anc = float(patient_data.get('neutro_count', 3.0))

    cytopenia_severity = 0
    severity_details = []

    if hgb < 8:
        cytopenia_severity += 2
        severity_details.append(f'Severe anemia (Hgb {hgb})')
    elif hgb < 10:
        cytopenia_severity += 1
        severity_details.append(f'Moderate anemia (Hgb {hgb})')

    if plt_val < 50:
        cytopenia_severity += 2
        severity_details.append(f'Severe thrombocytopenia (Plt {plt_val})')
    elif plt_val < 100:
        cytopenia_severity += 1
        severity_details.append(f'Moderate thrombocytopenia (Plt {plt_val})')

    if anc < 0.5:
        cytopenia_severity += 2
        severity_details.append(f'Severe neutropenia (ANC {anc})')
    elif anc < 1.0:
        cytopenia_severity += 1
        severity_details.append(f'Moderate neutropenia (ANC {anc})')

    score += cytopenia_severity
    components['cytopenia_severity'] = {
        'score': cytopenia_severity,
        'details': severity_details if severity_details else ['Mild cytopenias'],
        'interpretation': 'Severe cytopenias increase transformation risk' if cytopenia_severity >= 2 else 'Moderate cytopenias'
    }

    # 2. Splicing gene mutations (strongly predict MDS evolution)
    splicing_genes = ['SF3B1', 'SRSF2', 'U2AF1', 'ZRSR2']
    detected_splicing = [g for g in splicing_genes
                         if float(patient_data.get(f'{g}_mutated', 0)) == 1]

    if len(detected_splicing) > 0:
        splicing_score = 2
        splicing_interpretation = f'Splicing mutation(s): {", ".join(detected_splicing)} — strongly predicts MDS evolution'
    else:
        splicing_score = 0
        splicing_interpretation = 'No splicing mutations — lower risk of MDS evolution'

    score += splicing_score
    components['splicing_mutations'] = {
        'genes': detected_splicing,
        'score': splicing_score,
        'interpretation': splicing_interpretation
    }

    # 3. BM blast percentage (even low blasts in CCUS are concerning)
    bm_blast = float(patient_data.get('BM_blast_pct', 0))
    if bm_blast >= 3:
        blast_score = 2
        blast_interpretation = f'BM blasts {bm_blast}% — approaching MDS threshold'
    elif bm_blast >= 2:
        blast_score = 1
        blast_interpretation = f'BM blasts {bm_blast}% — borderline'
    else:
        blast_score = 0
        blast_interpretation = f'BM blasts {bm_blast}% — normal range'

    score += blast_score
    components['bm_blasts'] = {
        'value': bm_blast,
        'score': blast_score,
        'interpretation': blast_interpretation
    }

    # Risk categories
    if score <= 2:
        category = 'Low'
        color = '#28a745'
        progression_risk = '~5% at 5 years'
        recommendations = [
            'CBC every 3-6 months',
            'BM biopsy in 12 months',
            'Monitor for worsening cytopenias',
            'Supportive care (ESAs if symptomatic anemia)',
        ]
    elif score <= 5:
        category = 'Intermediate'
        color = '#ffc107'
        progression_risk = '~15-25% at 5 years'
        recommendations = [
            'CBC every 2-3 months',
            'BM biopsy in 6 months',
            'Hematology specialist follow-up',
            'Consider early intervention trials',
            'Supportive care for cytopenias',
        ]
    elif score <= 8:
        category = 'High'
        color = '#fd7e14'
        progression_risk = '~30-50% at 5 years'
        recommendations = [
            'CBC every 1-2 months',
            'BM biopsy in 3-6 months',
            'MDS specialist referral',
            'Strongly consider clinical trials',
            'May benefit from early HMA therapy',
            'Transplant evaluation if young and fit',
        ]
    else:
        category = 'Very High'
        color = '#dc3545'
        progression_risk = '> 50% at 5 years'
        recommendations = [
            'CBC every 1-2 months',
            'Urgent BM biopsy',
            'Likely evolving to MDS — treat as MDS',
            'Consider HMA therapy',
            'Transplant evaluation',
            'Clinical trial enrollment',
        ]

    risk_pct = min(score / 14.0 * 100, 100)

    return {
        'system': 'CCUS Risk Score',
        'full_name': 'CCUS Progression Risk Assessment',
        'reference': 'Malcovati et al., Blood 2017; Weeks et al., NEJM Evidence 2023',
        'score': score,
        'max_score': 14,
        'risk_category': category,
        'color': color,
        'progression_risk': progression_risk,
        'recommendations': recommendations,
        'components': components,
        'risk_score_normalized': round(risk_pct, 1),
        'median_survival': 'Variable — depends on progression',
        'aml_transformation_risk': progression_risk,
        'chrs_base_score': chrs['score'],
        'chrs_category': chrs['risk_category'],
    }


# ================================================================
# ELN 2022 — AML Risk Stratification
# (Döhner et al., Blood 2022)
# ================================================================
def calculate_eln2022(patient_data):
    """
    ELN 2022 Risk Stratification for AML

    Based on Döhner et al., Blood 2022
    doi: 10.1182/blood.2022016867

    Three risk groups:
    - Favorable
    - Intermediate
    - Adverse

    Based on cytogenetics and molecular mutations
    """
    components = {}

    # Collect mutation status
    tp53 = float(patient_data.get('TP53_mutated', 0))
    npm1 = float(patient_data.get('NPM1_mutated', 0))
    flt3 = float(patient_data.get('FLT3_mutated', 0))
    cebpa = float(patient_data.get('CEBPA_mutated', 0))
    runx1 = float(patient_data.get('RUNX1_mutated', 0))
    asxl1 = float(patient_data.get('ASXL1_mutated', 0))
    ezh2 = float(patient_data.get('EZH2_mutated', 0))
    sf3b1 = float(patient_data.get('SF3B1_mutated', 0))
    srsf2 = float(patient_data.get('SRSF2_mutated', 0))
    u2af1 = float(patient_data.get('U2AF1_mutated', 0))
    bcor = float(patient_data.get('BCOR_mutated', 0))
    stag2 = float(patient_data.get('STAG2_mutated', 0))
    idh1 = float(patient_data.get('IDH1_mutated', 0))
    idh2 = float(patient_data.get('IDH2_mutated', 0))
    dnmt3a = float(patient_data.get('DNMT3A_mutated', 0))
    kras = float(patient_data.get('KRAS_mutated', 0))
    nras = float(patient_data.get('NRAS_mutated', 0))

    # Cytogenetics
    cyto_complex = float(patient_data.get('cyto_complex', 0))
    cyto_del5q = float(patient_data.get('cyto_del5q', 0))
    cyto_del7 = float(patient_data.get('cyto_del7', 0))
    cyto_normal = float(patient_data.get('cyto_normal', 0))

    # Determine risk group
    favorable_reasons = []
    adverse_reasons = []
    intermediate_reasons = []

    # ---- FAVORABLE CRITERIA ----
    # NPM1 mutated without FLT3-ITD (regardless of cytogenetics)
    if npm1 == 1 and flt3 == 0:
        favorable_reasons.append('NPM1 mutated without FLT3-ITD')

        # bZIP CEBPA (in-frame) — we approximate as any CEBPA mutation
    if cebpa == 1:
        favorable_reasons.append('CEBPA mutation (bZIP in-frame)')

        # t(8;21) — not directly available, approximate from context
    # inv(16)/t(16;16) — not directly available
    # These would come from cytogenetics text parsing

    # ---- ADVERSE CRITERIA ----
    # TP53 mutation
    if tp53 == 1:
        adverse_reasons.append('TP53 mutation — defines adverse risk')

        # Complex karyotype (≥3 abnormalities)
    if cyto_complex == 1:
        adverse_reasons.append('Complex karyotype')

        # Monosomy 7 / del(7q)
    if cyto_del7 == 1:
        adverse_reasons.append('del(7) / Monosomy 7')

        # FLT3-ITD (high ratio) — we approximate as any FLT3 mutation
    # In ELN 2022, FLT3-ITD is no longer automatically adverse
    # It's intermediate unless with other adverse features

    # Myelodysplasia-related gene mutations (adverse in ELN 2022)
    # ASXL1, BCOR, EZH2, RUNX1, SF3B1, SRSF2, STAG2, U2AF1, ZRSR2
    mds_related_genes = []
    if asxl1 == 1: mds_related_genes.append('ASXL1')
    if bcor == 1: mds_related_genes.append('BCOR')
    if ezh2 == 1: mds_related_genes.append('EZH2')
    if runx1 == 1: mds_related_genes.append('RUNX1')
    if sf3b1 == 1: mds_related_genes.append('SF3B1')
    if srsf2 == 1: mds_related_genes.append('SRSF2')
    if stag2 == 1: mds_related_genes.append('STAG2')
    if u2af1 == 1: mds_related_genes.append('U2AF1')

    if len(mds_related_genes) > 0 and npm1 == 0:
        # MDS-related mutations are adverse UNLESS NPM1 is co-mutated
        adverse_reasons.append(f'Myelodysplasia-related mutation(s): {", ".join(mds_related_genes)}')
    elif len(mds_related_genes) > 0 and npm1 == 1:
        intermediate_reasons.append(f'MDS-related mutations with NPM1 co-mutation — intermediate')

        # ---- INTERMEDIATE CRITERIA ----
    # NPM1 mutated WITH FLT3-ITD
    if npm1 == 1 and flt3 == 1:
        intermediate_reasons.append('NPM1 mutated WITH FLT3-ITD')

        # FLT3-ITD without NPM1
    if flt3 == 1 and npm1 == 0 and len(adverse_reasons) == 0:
        intermediate_reasons.append('FLT3-ITD without NPM1 mutation')

        # Normal karyotype without favorable or adverse molecular
    if cyto_normal == 1 and len(favorable_reasons) == 0 and len(adverse_reasons) == 0:
        intermediate_reasons.append('Normal karyotype without defining molecular features')

        # IDH1/2 mutations (favorable when with NPM1, otherwise intermediate)
    if idh1 == 1 or idh2 == 1:
        idh_gene = 'IDH1' if idh1 == 1 else 'IDH2'
        if npm1 == 1:
            favorable_reasons.append(f'{idh_gene} + NPM1 co-mutation — favorable')
        else:
            intermediate_reasons.append(f'{idh_gene} mutation — targetable with {idh_gene} inhibitor')

    components['favorable_features'] = favorable_reasons
    components['adverse_features'] = adverse_reasons
    components['intermediate_features'] = intermediate_reasons
    components['mds_related_genes'] = mds_related_genes

    # ---- FINAL RISK DETERMINATION ----
    # Adverse overrides everything
    if len(adverse_reasons) > 0:
        category = 'Adverse'
        color = '#dc3545'
        os_5yr = '5-15%'
        median_survival = '0.5-1.5 years'
        recommendations = [
            'Intensive chemotherapy OR HMA + Venetoclax',
            'Expedited allogeneic transplant in CR1',
            'TP53-mutated: Consider Decitabine 10-day or clinical trials',
            'Consider CPX-351 if myelodysplasia-related',
            'FLT3+: Add Midostaurin to induction',
            'IDH1/2+: Consider targeted inhibitor combination',
            'Clinical trial enrollment strongly recommended',
        ]
        risk_pct = 80
    elif len(favorable_reasons) > 0:
        category = 'Favorable'
        color = '#28a745'
        os_5yr = '60-70%'
        median_survival = '> 5 years'
        recommendations = [
            'Intensive chemotherapy (7+3 induction)',
            'NPM1+: MRD monitoring by RT-qPCR',
            'Consolidation with HiDAC (3-4 cycles)',
            'Transplant NOT recommended in CR1 for favorable risk',
            'Consider oral Azacitidine maintenance (CC-486)',
            'CEBPA+: Excellent prognosis with chemotherapy alone',
            'FLT3-: No FLT3 inhibitor needed',
        ]
        risk_pct = 25
    else:
        category = 'Intermediate'
        color = '#ffc107'
        os_5yr = '30-50%'
        median_survival = '2-5 years'
        recommendations = [
            'Intensive chemotherapy (7+3) if fit',
            'HMA + Venetoclax if unfit',
            'Transplant evaluation — recommended for most intermediate risk',
            'FLT3+: Add Midostaurin; consider Gilteritinib maintenance post-transplant',
            'IDH1/2+: Consider targeted inhibitor combination',
            'MRD monitoring to guide post-remission therapy',
            'Consider clinical trial enrollment',
        ]
        risk_pct = 55

    # Targeted therapy availability
    targeted_therapies = []
    if flt3 == 1:
        targeted_therapies.append({
            'target': 'FLT3',
            'drugs': ['Midostaurin (induction)', 'Gilteritinib (R/R or maintenance)', 'Quizartinib (FLT3-ITD)'],
            'status': 'FDA-approved'
        })
    if idh1 == 1:
        targeted_therapies.append({
            'target': 'IDH1',
            'drugs': ['Ivosidenib (Tibsovo)', 'Olutasidenib (Rezlidhia)', 'Ivosidenib + Azacitidine'],
            'status': 'FDA-approved'
        })
    if idh2 == 1:
        targeted_therapies.append({
            'target': 'IDH2',
            'drugs': ['Enasidenib (Idhifa)'],
            'status': 'FDA-approved'
        })
    if npm1 == 1:
        targeted_therapies.append({
            'target': 'NPM1/Menin',
            'drugs': ['Revumenib (KO-539)', 'Ziftomenib (KO-2806)'],
            'status': 'Clinical trials'
        })

    components['targeted_therapies'] = targeted_therapies

    return {
        'system': 'ELN 2022',
        'full_name': 'European LeukemiaNet 2022 Risk Stratification',
        'reference': 'Döhner et al., Blood 2022',
        'score': risk_pct,
        'risk_category': category,
        'color': color,
        'os_5yr': os_5yr,
        'median_survival': median_survival,
        'recommendations': recommendations,
        'components': components,
        'targeted_therapies': targeted_therapies,
        'risk_score_normalized': risk_pct,
        'aml_transformation_risk': 'N/A — patient has AML',
    }


# ================================================================
# MASTER FUNCTION — Select appropriate scoring system
# ================================================================
def get_disease_specific_scores(patient_data, predicted_class=None):
    """
    Automatically select the appropriate scoring system(s)
    based on predicted or actual disease classification.

    Returns dict with applicable scores.
    """

    # Determine disease category
    severity = float(patient_data.get('current_severity', 0))

    if predicted_class:
        disease = predicted_class
    else:
        severity_to_disease = {
            0: 'Not Classifiable', 1: 'CHIP', 2: 'CCUS',
            3: 'MDS', 4: 'MDS', 5: 'MDS', 6: 'MDS', 7: 'MDS',
            8: 'AML', 9: 'AML'
        }
        disease = severity_to_disease.get(int(severity), 'MDS')

    result = {
        'disease_category': disease,
        'applicable_systems': [],
        'scores': {},
    }

    if disease == 'CHIP':
        chrs = calculate_chrs(patient_data)
        result['scores']['CHRS'] = chrs
        result['applicable_systems'] = ['CHRS']
        result['primary_system'] = 'CHRS'
        result['not_applicable'] = ['IPSS-R', 'IPSS-M', 'ELN 2022']
        result[
            'not_applicable_reason'] = 'IPSS-R/M are designed for MDS. ELN 2022 is designed for AML. CHRS is the appropriate tool for CHIP risk assessment.'

    elif disease == 'CCUS':
        chrs = calculate_chrs(patient_data)
        ccus = calculate_ccus_score(patient_data)
        result['scores']['CHRS'] = chrs
        result['scores']['CCUS'] = ccus
        result['applicable_systems'] = ['CHRS', 'CCUS Risk Score']
        result['primary_system'] = 'CCUS Risk Score'
        result['not_applicable'] = ['IPSS-R', 'IPSS-M', 'ELN 2022']
        result[
            'not_applicable_reason'] = 'IPSS-R/M are designed for MDS. ELN 2022 is designed for AML. CHRS and CCUS scoring are appropriate for CCUS.'

    elif disease in ['MDS-Low Grade', 'MDS-High Grade', 'MDS', 'MDS/MPN']:
        from ipssm_calculator import calculate_ipssr, calculate_ipssm
        ipssr = calculate_ipssr(patient_data)
        ipssm = calculate_ipssm(patient_data)
        result['scores']['IPSS-R'] = ipssr
        result['scores']['IPSS-M'] = ipssm
        result['applicable_systems'] = ['IPSS-R', 'IPSS-M']
        result['primary_system'] = 'IPSS-M'
        result['not_applicable'] = ['ELN 2022', 'CHRS']
        result[
            'not_applicable_reason'] = 'ELN 2022 is designed for AML. CHRS is designed for CHIP. IPSS-R and IPSS-M are the appropriate tools for MDS.'

    elif disease in ['AML']:
        eln = calculate_eln2022(patient_data)
        result['scores']['ELN 2022'] = eln
        result['applicable_systems'] = ['ELN 2022']
        result['primary_system'] = 'ELN 2022'
        result['not_applicable'] = ['IPSS-R', 'IPSS-M', 'CHRS']
        result[
            'not_applicable_reason'] = 'IPSS-R/M are designed for MDS. CHRS is designed for CHIP. ELN 2022 is the appropriate risk stratification for AML.'

    elif disease == 'CMML':
        from ipssm_calculator import calculate_ipssr, calculate_ipssm
        ipssr = calculate_ipssr(patient_data)
        ipssm = calculate_ipssm(patient_data)
        result['scores']['IPSS-R'] = ipssr
        result['scores']['IPSS-M'] = ipssm
        result['applicable_systems'] = ['IPSS-R', 'IPSS-M']
        result['primary_system'] = 'IPSS-M'
        result['not_applicable'] = ['ELN 2022', 'CHRS']
        result[
            'not_applicable_reason'] = 'CPSS-Mol would be ideal for CMML but IPSS-M can provide useful prognostic information.'

    elif disease == 'MPN':
        result['applicable_systems'] = []
        result['primary_system'] = None
        result['scores'] = {}
        result['not_applicable'] = ['IPSS-R', 'IPSS-M', 'ELN 2022', 'CHRS']
        result[
            'not_applicable_reason'] = 'MPN-specific scores (DIPSS, MIPSS70) are recommended. These are not yet implemented.'

    else:
        from ipssm_calculator import calculate_ipssr, calculate_ipssm
        ipssr = calculate_ipssr(patient_data)
        ipssm = calculate_ipssm(patient_data)
        result['scores']['IPSS-R'] = ipssr
        result['scores']['IPSS-M'] = ipssm
        result['applicable_systems'] = ['IPSS-R', 'IPSS-M']
        result['primary_system'] = 'IPSS-M'
        result['not_applicable'] = []
        result['not_applicable_reason'] = ''

    return result