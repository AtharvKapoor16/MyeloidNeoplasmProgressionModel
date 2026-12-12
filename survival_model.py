"""
Temporal Survival & Progression Prediction
============================================
- Cox Proportional Hazards model for time-to-progression
- Kaplan-Meier survival curves
- Time-based risk predictions (6mo, 1yr, 2yr, 5yr)

Requirements: pip install lifelines
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
import warnings

warnings.filterwarnings('ignore')

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index

    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    print("⚠️  Install lifelines: pip install lifelines")


# ================================================================
# ESTIMATE TIME BETWEEN ENCOUNTERS
# ================================================================
def estimate_temporal_data(df):
    """
    Estimate time-to-event from encounter data.

    Since we may not have exact dates, we estimate based on:
    - Encounter number gaps (typical follow-up intervals)
    - Disease severity (higher severity = shorter intervals)
    - Standard clinical follow-up patterns

    Typical intervals:
    - CHIP/CCUS: 6-12 months between visits
    - MDS low-risk: 3-6 months
    - MDS high-risk: 1-3 months
    - AML: 0.5-1 month (during treatment)
    """
    print("\n⏱️  Estimating temporal data...")

    # Severity to typical months between encounters
    severity_intervals = {
        -1: 6, 0: 12, 1: 12, 2: 9, 3: 6, 4: 6,
        5: 3, 6: 2, 7: 2, 8: 1, 9: 1
    }

    df = df.copy()
    df['estimated_months'] = 0.0
    df['event_occurred'] = 0
    df['time_to_event'] = 0.0

    for pid, group in df.groupby('patient_id'):
        group_sorted = group.sort_values('Encounter_Number')
        indices = group_sorted.index.values
        severities = group_sorted['severity_score'].values
        encounters = group_sorted['Encounter_Number'].values

        for i, idx in enumerate(indices):
            current_sev = severities[i]

            if i < len(indices) - 1:
                # Has future encounters
                next_sev = severities[i + 1]
                encounter_gap = encounters[i + 1] - encounters[i]

                # Estimate months based on severity and encounter gap
                base_interval = severity_intervals.get(int(current_sev), 6)
                estimated_time = base_interval * max(encounter_gap, 1)

                # Did progression occur?
                progressed = 1 if next_sev > current_sev and next_sev >= 0 else 0

                df.loc[idx, 'estimated_months'] = estimated_time
                df.loc[idx, 'event_occurred'] = progressed
                df.loc[idx, 'time_to_event'] = estimated_time

            else:
                # Last encounter — censored observation
                base_interval = severity_intervals.get(int(current_sev), 6)

                # For high severity, estimate shorter remaining time
                if current_sev >= 8:
                    censored_time = 6  # AML: assume 6 months follow-up
                elif current_sev >= 6:
                    censored_time = 12
                elif current_sev >= 4:
                    censored_time = 18
                else:
                    censored_time = 24

                df.loc[idx, 'estimated_months'] = censored_time
                df.loc[idx, 'event_occurred'] = 0  # Censored
                df.loc[idx, 'time_to_event'] = censored_time

                # Ensure minimum time > 0
    df['time_to_event'] = df['time_to_event'].clip(lower=0.5)

    print(f"   Events: {(df['event_occurred'] == 1).sum()}")
    print(f"   Censored: {(df['event_occurred'] == 0).sum()}")
    print(f"   Median time: {df['time_to_event'].median():.1f} months")

    return df


# ================================================================
# TRAIN SURVIVAL MODEL
# ================================================================
def train_survival_model(df, feature_cols):
    """
    Train a Cox Proportional Hazards model for time-to-progression.
    """
    if not HAS_LIFELINES:
        print("❌ lifelines not installed. Run: pip install lifelines")
        return None

    print("\n🏥 Training Survival Model (Cox PH)...")

    # Prepare data
    survival_cols = ['time_to_event', 'event_occurred'] + feature_cols
    surv_df = df[survival_cols].copy()

    # Remove rows with missing time
    surv_df = surv_df[surv_df['time_to_event'] > 0].copy()

    # Fill NaN
    surv_df = surv_df.fillna(0)

    # Remove constant columns
    non_constant = [c for c in feature_cols
                    if surv_df[c].nunique() > 1]

    # Select top features to avoid convergence issues
    # Cox PH can struggle with too many features
    if len(non_constant) > 30:
        # Use features with highest variance
        variances = surv_df[non_constant].var().sort_values(ascending=False)
        non_constant = variances.head(30).index.tolist()

    survival_cols_final = ['time_to_event', 'event_occurred'] + non_constant
    surv_df = surv_df[survival_cols_final]

    # Remove any infinite values
    surv_df = surv_df.replace([np.inf, -np.inf], np.nan).dropna()

    print(f"   Training samples: {len(surv_df)}")
    print(f"   Features: {len(non_constant)}")

    # Fit Cox model
    cph = CoxPHFitter(penalizer=0.1, l1_ratio=0.1)

    try:
        cph.fit(surv_df, duration_col='time_to_event',
                event_col='event_occurred', show_progress=False)

        # Concordance index
        c_index = cph.concordance_index_
        print(f"   ✅ Cox PH trained — C-index: {c_index:.3f}")

        # Print top coefficients
        summary = cph.summary
        top_hazards = summary['coef'].abs().sort_values(ascending=False).head(10)
        print(f"\n   Top 10 hazard contributors:")
        for feat, coef_abs in top_hazards.items():
            coef = summary.loc[feat, 'coef']
            hr = summary.loc[feat, 'exp(coef)']
            direction = '↑ risk' if coef > 0 else '↓ risk'
            print(f"   {feat:30s} HR={hr:.2f} ({direction})")

            # Fit Kaplan-Meier for overall survival curve
        kmf = KaplanMeierFitter()
        kmf.fit(surv_df['time_to_event'],
                event_observed=surv_df['event_occurred'],
                label='Overall')

        # Fit KM by severity groups
        km_by_severity = {}
        if 'current_severity' in surv_df.columns:
            for sev_group, sev_label in [(range(0, 3), 'CHIP/CCUS'),
                                         (range(3, 5), 'MDS-Low'),
                                         (range(5, 7), 'MDS-High'),
                                         (range(7, 10), 'AML/biTP53')]:
                mask = surv_df['current_severity'].isin(sev_group)
                if mask.sum() >= 10:
                    kmf_group = KaplanMeierFitter()
                    kmf_group.fit(surv_df.loc[mask, 'time_to_event'],
                                  event_observed=surv_df.loc[mask, 'event_occurred'],
                                  label=sev_label)
                    km_by_severity[sev_label] = {
                        'timeline': kmf_group.survival_function_.index.tolist(),
                        'survival': kmf_group.survival_function_.values.flatten().tolist(),
                        'median': float(kmf_group.median_survival_time_) if not np.isinf(
                            kmf_group.median_survival_time_) else None,
                        'n': int(mask.sum())
                    }

        return {
            'cox_model': cph,
            'features': non_constant,
            'c_index': c_index,
            'kmf_overall': kmf,
            'km_by_severity': km_by_severity,
            'overall_timeline': kmf.survival_function_.index.tolist(),
            'overall_survival': kmf.survival_function_.values.flatten().tolist(),
            'overall_median': float(kmf.median_survival_time_) if not np.isinf(kmf.median_survival_time_) else None,
        }

    except Exception as e:
        print(f"   ❌ Cox PH failed: {e}")
        print(f"   Falling back to parametric estimation...")
        return create_parametric_survival(surv_df, non_constant)


def create_parametric_survival(surv_df, feature_cols):
    """
    Fallback: parametric survival estimation using severity-based
    median survival times from literature.
    """
    print("   Using parametric survival estimation...")

    # Literature-based median survival by severity (months)
    severity_median_survival = {
        0: 120, 1: 120, 2: 84, 3: 72, 4: 48,
        5: 24, 6: 18, 7: 10, 8: 12, 9: 8
    }

    return {
        'cox_model': None,
        'features': feature_cols,
        'c_index': None,
        'parametric': True,
        'severity_median_survival': severity_median_survival,
        'km_by_severity': {},
    }


# ================================================================
# PREDICT SURVIVAL FOR A PATIENT
# ================================================================
def predict_survival(survival_data, patient_data, feature_cols=None):
    """
    Predict survival/progression timeline for a patient.

    Returns:
    - Survival probabilities at 6mo, 1yr, 2yr, 5yr
    - Median estimated time to progression
    - Risk over time curve
    """
    if survival_data is None:
        return get_parametric_prediction(patient_data)

    if survival_data.get('parametric', False):
        return get_parametric_prediction(patient_data,
                                         survival_data.get('severity_median_survival'))

    cph = survival_data['cox_model']
    features = survival_data['features']

    # Build patient feature vector
    patient_features = pd.DataFrame([{f: float(patient_data.get(f, 0))
                                      for f in features}])

    try:
        # Get survival function for this patient
        surv_func = cph.predict_survival_function(patient_features)
        timeline = surv_func.index.values
        survival_probs = surv_func.values.flatten()

        # Extract specific time points
        time_points = {
            '6_months': 6, '1_year': 12, '2_years': 24,
            '3_years': 36, '5_years': 60
        }

        survival_at_timepoints = {}
        for label, months in time_points.items():
            # Find closest time point
            if months <= timeline.max():
                idx = np.argmin(np.abs(timeline - months))
                survival_at_timepoints[label] = round(float(survival_probs[idx]) * 100, 1)
            else:
                # Extrapolate
                survival_at_timepoints[label] = round(float(survival_probs[-1]) * 100, 1)

                # Median survival time
        median_idx = np.argmin(np.abs(survival_probs - 0.5))
        if survival_probs[median_idx] <= 0.5:
            median_time = float(timeline[median_idx])
        else:
            median_time = None  # Median not reached

        # Hazard ratio relative to baseline
        partial_hazard = float(cph.predict_partial_hazard(patient_features).values[0])

        # Top risk contributors for this patient
        coefficients = cph.params_
        patient_vals = patient_features.iloc[0]
        contributions = []
        for feat in features:
            coef = coefficients.get(feat, 0)
            val = patient_vals.get(feat, 0)
            contribution = coef * val
            if abs(contribution) > 0.01:
                contributions.append({
                    'feature': feat,
                    'value': round(float(val), 2),
                    'hazard_ratio': round(float(np.exp(coef)), 2),
                    'contribution': round(float(contribution), 3),
                    'direction': 'Increases risk' if coef > 0 else 'Decreases risk'
                })

        contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)

        return {
            'model_type': 'Cox PH',
            'c_index': round(float(survival_data['c_index']), 3),
            'timeline': [round(float(t), 1) for t in timeline.tolist()[:100]],
            'survival_curve': [round(float(s) * 100, 1) for s in survival_probs.tolist()[:100]],
            'survival_at_timepoints': survival_at_timepoints,
            'median_survival_months': round(median_time, 1) if median_time else None,
            'median_survival_text': format_time(median_time) if median_time else 'Not reached',
            'partial_hazard': round(partial_hazard, 2),
            'hazard_interpretation': interpret_hazard(partial_hazard),
            'top_contributors': contributions[:10],
            'km_by_severity': survival_data.get('km_by_severity', {}),
        }

    except Exception as e:
        print(f"   Survival prediction error: {e}")
        return get_parametric_prediction(patient_data)


def get_parametric_prediction(patient_data, severity_medians=None):
    """
    Parametric survival prediction based on clinical features
    and published literature data.
    """
    if severity_medians is None:
        severity_medians = {
            0: 120, 1: 120, 2: 84, 3: 72, 4: 48,
            5: 24, 6: 18, 7: 10, 8: 12, 9: 8
        }

    current_severity = int(float(patient_data.get('current_severity', 0)))
    base_median = severity_medians.get(current_severity, 60)

    # Adjust based on molecular features
    tp53 = float(patient_data.get('TP53_mutated', 0))
    cyto_complex = float(patient_data.get('cyto_complex', 0))
    npm1 = float(patient_data.get('NPM1_mutated', 0))
    flt3 = float(patient_data.get('FLT3_mutated', 0))
    sf3b1 = float(patient_data.get('SF3B1_mutated', 0))
    asxl1 = float(patient_data.get('ASXL1_mutated', 0))
    runx1 = float(patient_data.get('RUNX1_mutated', 0))

    multiplier = 1.0
    adjustments = []

    if tp53 == 1:
        multiplier *= 0.4
        adjustments.append('TP53 mutation → 60% reduction in expected survival')
    if cyto_complex == 1:
        multiplier *= 0.5
        adjustments.append('Complex karyotype → 50% reduction')
    if npm1 == 1 and flt3 == 0:
        multiplier *= 1.5
        adjustments.append('NPM1+ / FLT3- → 50% improvement (favorable)')
    if flt3 == 1:
        multiplier *= 0.7
        adjustments.append('FLT3 mutation → 30% reduction')
    if sf3b1 == 1:
        multiplier *= 1.3
        adjustments.append('SF3B1 → 30% improvement (favorable in MDS)')
    if asxl1 == 1:
        multiplier *= 0.7
        adjustments.append('ASXL1 → 30% reduction')
    if runx1 == 1:
        multiplier *= 0.7
        adjustments.append('RUNX1 → 30% reduction')

        # Cytopenia adjustments
    hgb = float(patient_data.get('hgb', 14))
    plt_val = float(patient_data.get('plt', 200))
    if hgb < 8:
        multiplier *= 0.8
        adjustments.append(f'Severe anemia (Hgb {hgb}) → 20% reduction')
    if plt_val < 50:
        multiplier *= 0.8
        adjustments.append(f'Severe thrombocytopenia (Plt {plt_val}) → 20% reduction')

        # Blast adjustment
    bm_blast = float(patient_data.get('BM_blast_pct', 0))
    if bm_blast >= 20:
        multiplier *= 0.5
        adjustments.append(f'High blasts ({bm_blast}%) → 50% reduction')
    elif bm_blast >= 10:
        multiplier *= 0.7
        adjustments.append(f'Elevated blasts ({bm_blast}%) → 30% reduction')

    adjusted_median = max(base_median * multiplier, 1)

    # Generate survival curve (exponential model)
    # S(t) = exp(-t * ln(2) / median)
    lambda_param = np.log(2) / adjusted_median
    timeline = np.arange(0, max(adjusted_median * 3, 60), 0.5)
    survival_curve = np.exp(-lambda_param * timeline) * 100

    time_points = {
        '6_months': 6, '1_year': 12, '2_years': 24,
        '3_years': 36, '5_years': 60
    }

    survival_at_timepoints = {}
    for label, months in time_points.items():
        surv = np.exp(-lambda_param * months) * 100
        survival_at_timepoints[label] = round(float(surv), 1)

        # Determine if this is progression or overall survival context
    if current_severity >= 8:
        context = 'overall_survival'
        context_label = 'Estimated Overall Survival'
    elif current_severity >= 5:
        context = 'progression_free'
        context_label = 'Estimated Progression-Free Survival'
    else:
        context = 'time_to_progression'
        context_label = 'Estimated Time to Progression'

    return {
        'model_type': 'Parametric (Literature-based)',
        'c_index': None,
        'context': context,
        'context_label': context_label,
        'timeline': [round(float(t), 1) for t in timeline.tolist()[:120]],
        'survival_curve': [round(float(s), 1) for s in survival_curve.tolist()[:120]],
        'survival_at_timepoints': survival_at_timepoints,
        'median_survival_months': round(float(adjusted_median), 1),
        'median_survival_text': format_time(adjusted_median),
        'base_median_months': base_median,
        'base_median_text': format_time(base_median),
        'multiplier': round(multiplier, 2),
        'adjustments': adjustments,
        'km_by_severity': {},
        'severity_reference': {
            'CHIP/CCUS': '7-10+ years',
            'MDS-Low': '4-6 years',
            'MDS del5q/PMF': '3-4 years',
            'MDS-EB1': '~2 years',
            'MDS-EB2': '~1.5 years',
            'MDS-biTP53': '~10 months',
            'AML': '~12 months (varies widely by risk)',
            'AML-MR': '~8 months'
        }
    }


def format_time(months):
    """Format months into human-readable string"""
    if months is None:
        return 'Not reached'
    if months < 1:
        return f'{months * 30:.0f} days'
    if months < 12:
        return f'{months:.1f} months'
    years = months / 12
    remaining_months = months % 12
    if remaining_months < 1:
        return f'{years:.1f} years'
    return f'{years:.0f} years, {remaining_months:.0f} months'


def interpret_hazard(hr):
    """Interpret hazard ratio"""
    if hr > 3:
        return f'Very high risk (HR={hr:.1f}) — {hr:.1f}x higher hazard than baseline'
    elif hr > 2:
        return f'High risk (HR={hr:.1f}) — {hr:.1f}x higher hazard than baseline'
    elif hr > 1.5:
        return f'Moderately elevated risk (HR={hr:.1f})'
    elif hr > 1:
        return f'Slightly elevated risk (HR={hr:.1f})'
    elif hr > 0.5:
        return f'Below average risk (HR={hr:.1f}) — favorable'
    else:
        return f'Low risk (HR={hr:.1f}) — significantly favorable'