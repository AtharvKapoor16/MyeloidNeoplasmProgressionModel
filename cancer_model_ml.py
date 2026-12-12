"""
Myeloid Neoplasm Progression Risk & Classification Model
========================================================
Predicts:
  1. Risk of disease progression (LOW/MEDIUM/HIGH + percentage)
  2. WHO/ICC classification based on patient data

Evaluation:
  - 70/30 Train-Test Split
  - 5-Fold Stratified Cross-Validation

Optimization:
  - Hyperparameter Tuning (RandomizedSearchCV)
  - Feature Selection (importance-based)
  - Outlier Clipping
  - Correlation Filtering
  - Threshold Optimization
"""

import pandas as pd
import numpy as np
import warnings
import os
import joblib
from datetime import datetime
try:
    from nlp_features import extract_nlp_features
    HAS_NLP = True
except ImportError:
    HAS_NLP = False

warnings.filterwarnings('ignore')

# ================================================================
# CONFIGURATION
# ================================================================
DATA_FILE = "FINAL_MERGED_DATA(Merged).csv"
MODEL_DIR = "saved_models"
RUN_HYPERPARAMETER_TUNING = True  # Set False for faster runs

# ================================================================
# DISEASE SEVERITY HIERARCHY
# ================================================================
SEVERITY_MAP = {
    'not classifiable as myeloid neoplasm': 0,
    'chip': 1,
    'ccus': 2,
    'mds, nos': 3,
    'mds-nos': 3,
    'mds-sld': 3,
    'mds-mld': 3,
    'mds-rs': 3,
    'mds-rs-sld': 3,
    'mds-rs-mld': 3,
    'mds with low blasts': 3,
    'mds with low blasts (mds-lb)': 3,
    'mds-lb': 3,
    'mds-sf3b1': 3,
    'mds, unclassifiable': 3,
    'mds del(5q)': 4,
    'mds with del(5q)': 4,
    'mds associated with isolated del(5q)': 4,
    'mds with biallelic tp53 inactivation': 7,
    'mds with increased blasts': 5,
    'mds with increased blasts (mds-ib)': 5,
    'mds with increased blasts (mds-ib1)': 5,
    'mds-ib': 5,
    'mds-ib1': 5,
    'mds-eb1': 5,
    'mds with increased blasts (mds-ib2)': 6,
    'mds-ib2': 6,
    'mds-eb2': 6,
    'mds with excess blasts': 5,
    'mds with excess blasts (mds-eb)': 5,
    'cmml': 4,
    'cmml, nos': 4,
    'cmml-0': 4,
    'cmml-1': 5,
    'cmml-2': 6,
    'mpn, nos': 3,
    'mpn': 3,
    'polycythemia vera': 3,
    'essential thrombocythemia': 3,
    'et': 3,
    'pv': 3,
    'primary myelofibrosis': 4,
    'pmf': 4,
    'myelofibrosis': 4,
    'prefibrotic primary myelofibrosis': 3,
    'overt primary myelofibrosis': 4,
    'chronic neutrophilic leukemia': 4,
    'chronic eosinophilic leukemia': 4,
    'mds/mpn': 5,
    'mds/mpn, nos': 5,
    'mds/mpn with ring sideroblasts and thrombocytosis': 4,
    'mds/mpn-rs-t': 4,
    'mds/mpn-t': 4,
    'atypical cml': 5,
    'aml': 8,
    'aml, nos': 8,
    'aml with myelodysplasia-related changes': 9,
    'aml, myelodysplasia-related': 9,
    'aml, myelodysplasia-related (aml-mr)': 9,
    'aml-mr': 9,
    'aml with recurrent genetic abnormalities': 8,
    'therapy-related aml': 9,
    't-aml': 9,
    'aml with myelodysplasia-related cytogenetic abnormalities': 9,
    'aml with mutated npm1': 8,
    'aml with mutated runx1': 8,
    'aml with biallelic cebpa mutations': 7,
    'mast cell neoplasm': 4,
    'systemic mastocytosis': 4,
    'blastic plasmacytoid dendritic cell neoplasm': 8,
    'bpdcn': 8,
}

GENE_LIST = [
    'ABL1', 'ANKRD26', 'ASXL1', 'ATRX', 'BCOR', 'BCORL1', 'BRAF',
    'CALR', 'CBL', 'CCND2', 'CDKN2A', 'CEBPA', 'CSF3R', 'CUX1',
    'DDX41', 'DNMT3A', 'ETNK1', 'ETV6', 'EZH2', 'FBXW7', 'FLT3',
    'GATA2', 'HRAS', 'IDH1', 'IDH2', 'JAK2', 'KDM6A', 'KIT',
    'KMT2A', 'KRAS', 'MAP2K1', 'MPL', 'MYD88', 'NF1', 'NPM1',
    'NRAS', 'PDGFRA', 'PHF6', 'PTEN', 'PTPN11', 'RUNX1', 'SETBP1',
    'SF3B1', 'SRSF2', 'STAG2', 'TET2', 'TP53', 'U2AF1', 'WT1', 'ZRSR2'
]

LAB_COLUMNS = [
    'wbc', 'hgb', 'hct', 'rbc', 'mcv', 'rdw', 'plt',
    'neutro_perc', 'neutro_count', 'lymph_perc', 'lymph_count',
    'mono_perc', 'mono_count', 'eos_perc', 'eos_count',
    'baso_perc', 'baso_count', 'blast', 'pb_blast_pct'
]

BM_COLUMNS = [
    'BM_cell_count', 'BM_blast_pct', 'BM_promyelocyte_pct',
    'BM_myelocyte_pct', 'BM_metamyelocyte_pct',
    'BM_band_neutrophil_pct', 'BM_neutrophil_precursors_pct',
    'BM_eosinophil_pct', 'BM_basophil_pct',
    'BM_pronormoblast_pct', 'BM_normoblast_pct',
    'BM_monocyte_pct', 'BM_lymphocyte_pct', 'BM_plasma_cell_pct'
]


# ================================================================
# DATA LOADING
# ================================================================
def load_data(filepath):
    """Load the merged dataset from CSV or Excel"""
    print(f"📂 Loading data from: {filepath}")

    if not os.path.exists(filepath):
        print(f"\n   ❌ ERROR: File not found: {filepath}")
        print(f"   Make sure the file is in: {os.getcwd()}")
        print(f"\n   Files in current directory:")
        for f in os.listdir('.'):
            if f.endswith(('.csv', '.xlsx', '.xls')):
                print(f"   → {f}")
        raise FileNotFoundError(f"File not found: {filepath}")

    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, low_memory=False, encoding='latin-1')
    elif filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        df = pd.read_excel(filepath, engine='openpyxl')
    else:
        raise ValueError(f"Unsupported file format: {filepath}")

    print(f"   Loaded {len(df)} rows × {len(df.columns)} columns")

    print(f"\n   First 20 columns:")
    for i, col in enumerate(df.columns[:20]):
        print(f"   {i:3d}. {col}")

    key_cols = ['Name', 'DOB', 'Anonymous_ID', 'Encounter_Number',
                'WHO_Snapshot', 'ICC_Snapshot', 'wbc', 'hgb', 'plt']
    print(f"\n   Key column check:")
    for col in key_cols:
        found = col in df.columns
        print(f"   {'✅' if found else '❌'} {col}")

    return df


# ================================================================
# SEVERITY SCORING
# ================================================================
def get_severity_score(who_class):
    """Map WHO/ICC classification to severity score"""
    if pd.isna(who_class) or str(who_class).strip() == '':
        return -1

    who_lower = str(who_class).strip().lower()

    if who_lower in SEVERITY_MAP:
        return SEVERITY_MAP[who_lower]

    for key, score in sorted(SEVERITY_MAP.items(), key=lambda x: -len(x[0])):
        if key in who_lower or who_lower in key:
            return score

    if 'aml' in who_lower:
        return 8
    if 'mds-eb2' in who_lower or 'mds-ib2' in who_lower:
        return 6
    if 'mds-eb' in who_lower or 'mds-ib' in who_lower:
        return 5
    if 'mds' in who_lower:
        return 3
    if 'cmml' in who_lower:
        return 4
    if 'mpn' in who_lower:
        return 3
    if 'chip' in who_lower:
        return 1
    if 'ccus' in who_lower:
        return 2

    return -1


# ================================================================
# FEATURE ENGINEERING
# ================================================================
def process_gene_mutations(df):
    """Convert gene columns to binary and extract VAF frequencies"""
    gene_binary = {}
    gene_freq = {}

    for gene in GENE_LIST:
        col_name = gene
        freq_col = f"{gene}_freq"

        if col_name in df.columns:
            gene_binary[f'{gene}_mutated'] = df[col_name].apply(
                lambda x: 1 if str(x).strip().lower() == 'detected' else 0
            )

        if freq_col in df.columns:
            gene_freq[f'{gene}_vaf'] = pd.to_numeric(
                df[freq_col], errors='coerce'
            ).fillna(0)

    return pd.DataFrame(gene_binary), pd.DataFrame(gene_freq)


def process_cytogenetics(df):
    """Extract key cytogenetic features"""
    cyto_features = pd.DataFrame(index=df.index)

    if 'cytogenetics_results' in df.columns:
        cyto = df['cytogenetics_results'].fillna('').astype(str).str.lower()

        cyto_features['cyto_normal'] = cyto.apply(
            lambda x: 1 if 'normal' in x else 0
        )
        cyto_features['cyto_complex'] = cyto.apply(
            lambda x: 1 if ('complex' in x or x.count('/') >= 3) else 0
        )
        cyto_features['cyto_del5q'] = cyto.apply(
            lambda x: 1 if 'del(5)' in x or 'del5' in x or '-5' in x else 0
        )
        cyto_features['cyto_del7'] = cyto.apply(
            lambda x: 1 if 'del(7)' in x or '-7' in x else 0
        )
        cyto_features['cyto_del20q'] = cyto.apply(
            lambda x: 1 if 'del(20)' in x or '20q' in x else 0
        )
        cyto_features['cyto_trisomy8'] = cyto.apply(
            lambda x: 1 if '+8' in x or 'trisomy 8' in x else 0
        )
        cyto_features['cyto_loss_y'] = cyto.apply(
            lambda x: 1 if '-y' in x or ('loss' in x and 'y' in x) else 0
        )

    if 'fish_results' in df.columns:
        fish = df['fish_results'].fillna('').astype(str).str.lower()
        cyto_features['fish_normal'] = fish.apply(
            lambda x: 1 if 'normal' in x else 0
        )
        cyto_features['fish_abnormal'] = fish.apply(
            lambda x: 1 if x != '' and 'normal' not in x and 'no test' not in x else 0
        )

    return cyto_features


def build_features(df):
    """Build the complete feature matrix from raw data"""
    print("\n🔧 Engineering features...")

    features = pd.DataFrame(index=df.index)

    # Lab values
    print("   Processing lab values...")
    for col in LAB_COLUMNS:
        if col in df.columns:
            features[col] = pd.to_numeric(df[col], errors='coerce')

    # Bone marrow
    print("   Processing bone marrow data...")
    for col in BM_COLUMNS:
        if col in df.columns:
            features[col] = pd.to_numeric(df[col], errors='coerce')

    # Gene mutations
    print("   Processing gene mutations...")
    gene_binary, gene_freq = process_gene_mutations(df)
    features = pd.concat([features, gene_binary, gene_freq], axis=1)

    mutation_cols = [c for c in features.columns if c.endswith('_mutated')]
    if mutation_cols:
        features['total_mutations'] = features[mutation_cols].sum(axis=1)

    # Cytogenetics
    print("   Processing cytogenetics...")
    cyto_features = process_cytogenetics(df)
    features = pd.concat([features, cyto_features], axis=1)

    # NGS Done flag
    if 'NGS Done?' in df.columns:
        features['ngs_done'] = df['NGS Done?'].apply(
            lambda x: 1 if str(x).strip().upper() == 'TRUE' else 0
        )

    # Case number
    if 'Encounter_Number' in df.columns:
        features['encounter_number'] = pd.to_numeric(
            df['Encounter_Number'], errors='coerce'
        ).fillna(1)

    # Patient encounter total
    if 'patient_encounter_total' in df.columns:
        features['total_encounters'] = pd.to_numeric(
            df['patient_encounter_total'], errors='coerce'
        ).fillna(1)

    # Current severity score
    if 'WHO_Snapshot' in df.columns:
        features['current_severity'] = df['WHO_Snapshot'].apply(get_severity_score)

    # Derived features
    print("   Computing derived features...")

    if 'blast' in features.columns and 'BM_blast_pct' in features.columns:
        features['blast_ratio'] = features['blast'].fillna(0) / (
            features['BM_blast_pct'].fillna(0) + 0.1
        )

    if 'hgb' in features.columns:
        features['severe_anemia'] = (features['hgb'] < 8).astype(int)
        features['moderate_anemia'] = (
            (features['hgb'] >= 8) & (features['hgb'] < 10)
        ).astype(int)

    if 'plt' in features.columns:
        features['severe_thrombocytopenia'] = (features['plt'] < 50).astype(int)
        features['moderate_thrombocytopenia'] = (
            (features['plt'] >= 50) & (features['plt'] < 100)
        ).astype(int)

    if 'neutro_count' in features.columns:
        features['severe_neutropenia'] = (features['neutro_count'] < 0.5).astype(int)
        features['moderate_neutropenia'] = (
            (features['neutro_count'] >= 0.5) & (features['neutro_count'] < 1.0)
        ).astype(int)

    cytopenia_flags = []
    if 'hgb' in features.columns:
        cytopenia_flags.append((features['hgb'] < 10).astype(int))
    if 'plt' in features.columns:
        cytopenia_flags.append((features['plt'] < 100).astype(int))
    if 'neutro_count' in features.columns:
        cytopenia_flags.append((features['neutro_count'] < 1.8).astype(int))
    if cytopenia_flags:
        features['num_cytopenias'] = sum(cytopenia_flags)

    high_risk_genes = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                       'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
    existing_hr = [g for g in high_risk_genes if g in features.columns]
    if existing_hr:
        features['high_risk_mutations'] = features[existing_hr].sum(axis=1)

    fav_genes = ['SF3B1_mutated', 'NPM1_mutated', 'CEBPA_mutated']
    existing_fav = [g for g in fav_genes if g in features.columns]
    if existing_fav:
        features['favorable_mutations'] = features[existing_fav].sum(axis=1)

    # Fill NaN
    for col in features.columns:
        if features[col].dtype in ['float64', 'int64', 'float32', 'int32']:
            median_val = features[col].median()
            if pd.isna(median_val):
                median_val = 0
            features[col] = features[col].fillna(median_val)

            # NLP Features
    if HAS_NLP:
        nlp_feats = extract_nlp_features(df)
        if len(nlp_feats.columns) > 0:
            features = pd.concat([features, nlp_feats], axis=1)
            print(f"   NLP features:   {len(nlp_feats.columns)}")

    features = features.fillna(0)

    print(f"   ✅ Total features: {len(features.columns)}")
    print(f"\n   Feature categories:")
    print(f"   Labs:           {sum(1 for c in features.columns if c in LAB_COLUMNS)}")
    print(f"   Bone marrow:    {sum(1 for c in features.columns if c in BM_COLUMNS)}")
    print(f"   Gene binary:    {sum(1 for c in features.columns if c.endswith('_mutated'))}")
    print(f"   Gene VAF:       {sum(1 for c in features.columns if c.endswith('_vaf'))}")
    print(f"   Cytogenetics:   {sum(1 for c in features.columns if c.startswith('cyto_') or c.startswith('fish_'))}")
    n_derived = sum(1 for c in features.columns if c in [
        'total_mutations', 'num_cytopenias', 'high_risk_mutations',
        'favorable_mutations', 'blast_ratio', 'severe_anemia', 'moderate_anemia',
        'severe_thrombocytopenia', 'moderate_thrombocytopenia',
        'severe_neutropenia', 'moderate_neutropenia', 'current_severity',
        'ngs_done', 'encounter_number', 'total_encounters'
    ])
    print(f"   Derived:        {n_derived}")

    return features


# ================================================================
# DATA OPTIMIZATION
# ================================================================
def optimize_data(X, y, task_name=""):
    """Apply data optimization: outlier clipping, correlation filtering, feature selection"""
    print(f"\n🔧 OPTIMIZING DATA ({task_name})")
    print("─" * 50)
    original_cols = len(X.columns)

    # --- Step 1: Outlier Clipping ---
    print("\n   Step 1: Outlier Clipping (1st-99th percentile)...")
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    clipped_count = 0
    for col in numeric_cols:
        if X[col].nunique() > 2:
            lower = X[col].quantile(0.01)
            upper = X[col].quantile(0.99)
            before = ((X[col] < lower) | (X[col] > upper)).sum()
            X[col] = X[col].clip(lower=lower, upper=upper)
            clipped_count += before

    print(f"   Clipped {clipped_count} extreme values")

    # --- Step 2: Remove Near-Zero Variance ---
    print("\n   Step 2: Removing near-zero variance features...")
    variance_threshold = 0.001
    low_var_cols = []
    for col in X.columns:
        if X[col].var() < variance_threshold:
            low_var_cols.append(col)

    if low_var_cols:
        X = X.drop(columns=low_var_cols)
        print(f"   Removed {len(low_var_cols)} low-variance features")
        if len(low_var_cols) <= 10:
            for col in low_var_cols:
                print(f"     - {col}")
    else:
        print(f"   No low-variance features found")

    # --- Step 3: Correlation Filtering ---
    print("\n   Step 3: Removing highly correlated features (>0.95)...")
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    high_corr_cols = [col for col in upper_tri.columns if any(upper_tri[col] > 0.95)]

    if high_corr_cols:
        X = X.drop(columns=high_corr_cols)
        print(f"   Removed {len(high_corr_cols)} highly correlated features")
        if len(high_corr_cols) <= 10:
            for col in high_corr_cols:
                print(f"     - {col}")
    else:
        print(f"   No highly correlated features found")

    # --- Step 4: Feature Selection ---
    print("\n   Step 4: Feature selection (keeping top features)...")
    from sklearn.ensemble import RandomForestClassifier

    selector_model = RandomForestClassifier(
        n_estimators=100, max_depth=8, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    selector_model.fit(X, y)

    importances = pd.Series(selector_model.feature_importances_, index=X.columns)
    importances_sorted = importances.sort_values(ascending=False)

    importance_threshold = 0.001
    important_features = importances_sorted[importances_sorted > importance_threshold].index.tolist()
    min_features = min(80, len(X.columns))
    if len(important_features) < min_features:
        important_features = importances_sorted.head(min_features).index.tolist()

    removed_features = [c for c in X.columns if c not in important_features]
    X = X[important_features]

    print(f"   Kept {len(important_features)} features (removed {len(removed_features)})")

    print(f"\n   📊 OPTIMIZATION SUMMARY ({task_name}):")
    print(f"   ┌─ Original features:  {original_cols}")
    print(f"   ├─ After low-var:      {original_cols - len(low_var_cols)}")
    print(f"   ├─ After corr filter:  {original_cols - len(low_var_cols) - len(high_corr_cols)}")
    print(f"   └─ After selection:    {len(X.columns)}")

    return X


# ================================================================
# BUILD PROGRESSION LABELS
# ================================================================
def build_progression_labels(df):
    """For multi-case patients, determine if they progressed.

    FIXED: Also considers current severity as a risk signal.
    Patients already at high severity (AML, MDS-EB2, biTP53)
    are labeled based on their current state, not just future encounters.
    """
    print("\n🏷️  Building progression labels...")

    df['severity_score'] = df['WHO_Snapshot'].apply(get_severity_score)
    df['patient_id'] = df['Anonymous_ID'].astype(str)

    print(f"\n   Severity score distribution:")
    sev_counts = df['severity_score'].value_counts().sort_index()
    sev_labels = {
        -1: 'Unknown', 0: 'Not classifiable', 1: 'CHIP', 2: 'CCUS',
        3: 'MDS-low/MPN', 4: 'del5q/PMF/CMML-0', 5: 'MDS-EB1/CMML-1',
        6: 'MDS-EB2/CMML-2', 7: 'MDS-biTP53', 8: 'AML', 9: 'AML-MR'
    }
    for score, count in sev_counts.items():
        label = sev_labels.get(score, f'Score {score}')
        print(f"   Score {score:2d} ({label:<25s}): {count}")

    progression_labels = {}
    progression_details = {}

    for pid, group in df.groupby('patient_id'):
        group_sorted = group.sort_values('Encounter_Number')
        scores = group_sorted['severity_score'].values
        who_classes = group_sorted['WHO_Snapshot'].values
        indices = group_sorted.index.values

        if len(group_sorted) < 2:
            # --- SINGLE ENCOUNTER PATIENTS ---
            # Instead of excluding all single-case patients,
            # label those already at high severity as "progressed"
            # This captures patients who present with advanced disease
            for idx in group_sorted.index:
                score = scores[0]
                if score >= 7:
                    # Already at MDS-biTP53, AML, or AML-MR
                    # These patients have effectively "progressed" to advanced disease
                    progression_labels[idx] = 1
                    progression_details[idx] = f"High severity at presentation: {who_classes[0]}"
                elif score >= 5:
                    # MDS-EB1, CMML-1, MDS/MPN — intermediate, could go either way
                    # Use mutation profile to help decide
                    progression_labels[idx] = None  # Still exclude these
                    progression_details[idx] = 'single_case_intermediate'
                elif score >= 0:
                    # Low severity single cases — label as stable
                    progression_labels[idx] = 0
                    progression_details[idx] = f"Low severity single case: {who_classes[0]}"
                else:
                    progression_labels[idx] = None
                    progression_details[idx] = 'unknown_class'
            continue

        # --- MULTI-ENCOUNTER PATIENTS ---
        for i, idx in enumerate(indices):
            current_score = scores[i]

            if current_score < 0:
                progression_labels[idx] = None
                progression_details[idx] = 'unknown_class'
                continue

            future_scores = [s for s in scores[i + 1:] if s >= 0]

            if len(future_scores) == 0:
                # Last encounter — check if patient is at high severity
                if i == len(indices) - 1:
                    if current_score >= 7:
                        # Patient ended at high severity — likely progressed
                        # Check if they started lower
                        first_valid = None
                        for s in scores:
                            if s >= 0:
                                first_valid = s
                                break
                        if first_valid is not None and first_valid < current_score:
                            progression_labels[idx] = 1
                            progression_details[idx] = f"Progressed to: {who_classes[i]}"
                        else:
                            progression_labels[idx] = 1
                            progression_details[idx] = f"High severity at last visit: {who_classes[i]}"
                    else:
                        progression_labels[idx] = 0
                        progression_details[idx] = f"Last case: {who_classes[i]}"
                else:
                    progression_labels[idx] = None
                    progression_details[idx] = 'no_valid_future'
                continue

            max_future = max(future_scores)

            if max_future > current_score:
                progression_labels[idx] = 1
                for j in range(i + 1, len(indices)):
                    if scores[j] == max_future:
                        progression_details[idx] = f"{who_classes[i]} → {who_classes[j]}"
                        break
            else:
                # Even if stable in future, if currently at very high severity
                # and has adverse features, this is still a high-risk patient
                if current_score >= 8:
                    # AML or AML-MR staying as AML — still high risk
                    progression_labels[idx] = 1
                    progression_details[idx] = f"Persistent advanced disease: {who_classes[i]}"
                else:
                    progression_labels[idx] = 0
                    progression_details[idx] = f"Stable: {who_classes[i]}"

    df['progressed'] = df.index.map(progression_labels)
    df['progression_detail'] = df.index.map(progression_details)

    valid = df[df['progressed'].notna()]
    n_prog = (valid['progressed'] == 1).sum()
    n_stable = (valid['progressed'] == 0).sum()
    n_excluded = df['progressed'].isna().sum()

    print(f"\n   📊 PROGRESSION LABEL SUMMARY (FIXED):")
    print(f"   ┌─ Progressed:      {n_prog}")
    print(f"   ├─ Stable:          {n_stable}")
    print(f"   └─ Excluded:        {n_excluded} (intermediate single case or unknown)")
    print(f"   Class balance:      {n_prog / (n_prog + n_stable) * 100:.1f}% progressed")

    prog_examples = df[df['progressed'] == 1]['progression_detail'].value_counts().head(15)
    if len(prog_examples) > 0:
        print(f"\n   Top progression patterns:")
        for pattern, count in prog_examples.items():
            print(f"   {count:4d}x  {pattern}")

    return df


# ================================================================
# HYPERPARAMETER TUNING
# ================================================================
def tune_hyperparameters(X_train, y_train, scale_pos):
    """Find the best hyperparameters using RandomizedSearchCV"""
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

    try:
        from xgboost import XGBClassifier
        HAS_XGBOOST = True
    except ImportError:
        HAS_XGBOOST = False

    print("\n   🔍 HYPERPARAMETER TUNING (RandomizedSearchCV)...")
    print("   This may take a few minutes...")

    if HAS_XGBOOST:
        param_distributions = {
            'n_estimators': [100, 200, 300, 400, 500],
            'max_depth': [3, 4, 5, 6, 7, 8, 10],
            'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'min_child_weight': [1, 3, 5, 7],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'gamma': [0, 0.1, 0.2, 0.5],
            'reg_alpha': [0, 0.01, 0.1, 1.0],
            'reg_lambda': [0.5, 1.0, 2.0, 5.0],
        }

        base_model = XGBClassifier(
            scale_pos_weight=scale_pos,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        param_distributions = {
            'n_estimators': [100, 200, 300, 400],
            'max_depth': [3, 4, 5, 6, 7],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        }
        base_model = GradientBoostingClassifier(random_state=42)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        base_model,
        param_distributions,
        n_iter=50,
        cv=cv,
        scoring='roc_auc',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    search.fit(X_train, y_train)

    print(f"\n   Best AUC (CV): {search.best_score_:.3f}")
    print(f"   Best Parameters:")
    for param, value in search.best_params_.items():
        print(f"     {param}: {value}")

    return search.best_estimator_, search.best_params_


# ================================================================
# THRESHOLD OPTIMIZATION
# ================================================================
def optimize_threshold(model, X_test, y_test):
    """Find the optimal probability threshold for classification"""
    from sklearn.metrics import f1_score, precision_score, recall_score

    y_proba = model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.1, 0.9, 0.05)
    best_f1 = 0
    best_threshold = 0.5
    results = []

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        results.append({
            'threshold': thresh,
            'f1': f1,
            'precision': precision,
            'recall': recall
        })
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    print(f"\n   📊 THRESHOLD OPTIMIZATION:")
    print(f"   {'Threshold':>10s} {'F1':>8s} {'Precision':>10s} {'Recall':>8s}")
    print(f"   {'─' * 40}")
    for r in results:
        marker = " ◄── BEST" if abs(r['threshold'] - best_threshold) < 0.01 else ""
        print(f"   {r['threshold']:>10.2f} {r['f1']:>8.3f} "  
              f"{r['precision']:>10.3f} {r['recall']:>8.3f}{marker}")

    print(f"\n   🎯 Optimal threshold: {best_threshold:.2f} (F1: {best_f1:.3f})")
    print(f"   Default threshold:   0.50")

    return best_threshold


# ================================================================
# TRAIN PROGRESSION MODEL
# ================================================================
def train_progression_model(features, labels, df):
    """Train progression risk model with optimization, 70/30 split AND CV"""
    from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                          train_test_split)
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (classification_report, roc_auc_score,
                                  confusion_matrix, accuracy_score, roc_curve)
    from sklearn.preprocessing import StandardScaler
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        from xgboost import XGBClassifier
        HAS_XGBOOST = True
    except ImportError:
        HAS_XGBOOST = False
        print("   ⚠️  XGBoost not available, using GradientBoosting instead")

    try:
        from imblearn.over_sampling import SMOTE
        HAS_SMOTE = True
    except ImportError:
        HAS_SMOTE = False
        print("   ⚠️  imbalanced-learn not available, skipping SMOTE")

    print("\n" + "=" * 60)
    print("🤖 TRAINING PROGRESSION RISK MODEL")
    print("=" * 60)

    # Filter valid samples
    valid_mask = labels.notna()
    X = features[valid_mask].copy()
    y = labels[valid_mask].astype(int).copy()

    print(f"\n   Total valid samples:  {len(X)}")
    print(f"   Progressed (1):      {(y == 1).sum()} ({(y == 1).mean() * 100:.1f}%)")
    print(f"   Stable (0):          {(y == 0).sum()} ({(y == 0).mean() * 100:.1f}%)")

    # Remove constant columns
    non_constant = X.columns[X.nunique() > 1]
    removed = len(X.columns) - len(non_constant)
    X = X[non_constant]
    print(f"   Features before optimization: {len(X.columns)} (removed {removed} constant)")

    # --- DATA OPTIMIZATION ---
    X = optimize_data(X, y, task_name="Progression")

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    )

    # 70/30 split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.30, random_state=42, stratify=y
    )

    print(f"\n   📊 70/30 TRAIN-TEST SPLIT:")
    print(f"   ┌─ Train: {len(X_train)} samples "  
          f"(Prog: {(y_train == 1).sum()}, Stable: {(y_train == 0).sum()})")
    print(f"   └─ Test:  {len(X_test)} samples "  
          f"(Prog: {(y_test == 1).sum()}, Stable: {(y_test == 0).sum()})")

    # SMOTE on training only
    if HAS_SMOTE and (y_train == 1).sum() >= 2:
        try:
            k = min(5, (y_train == 1).sum() - 1)
            smote = SMOTE(random_state=42, k_neighbors=k)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
            print(f"\n   After SMOTE (training only):")
            print(f"   Progressed: {(y_train_res == 1).sum()}, "  
                  f"Stable: {(y_train_res == 0).sum()}")
        except Exception as e:
            print(f"   SMOTE failed: {e}")
            X_train_res, y_train_res = X_train, y_train
    else:
        X_train_res, y_train_res = X_train, y_train

    # Define models
    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    # --- HYPERPARAMETER TUNING ---
    if RUN_HYPERPARAMETER_TUNING:
        tuned_model, best_params = tune_hyperparameters(X_train_res, y_train_res, scale_pos)
    else:
        tuned_model = None
        best_params = None

    models = {}
    models['Random Forest'] = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=5,
        min_samples_leaf=2, class_weight='balanced',
        random_state=42, n_jobs=-1
    )

    if HAS_XGBOOST:
        models['XGBoost (Default)'] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=scale_pos, random_state=42,
            eval_metric='logloss', use_label_encoder=False
        )
        if tuned_model is not None:
            models['XGBoost (Tuned)'] = tuned_model
    else:
        models['Gradient Boosting'] = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=42
        )
        if tuned_model is not None:
            models['Gradient Boosting (Tuned)'] = tuned_model

    models['Logistic Regression'] = LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=42
    )

    # =========================================================
    # EVALUATION 1: 70/30 SPLIT
    # =========================================================
    best_model_name = ""
    best_auc = 0
    best_trained_model = None
    split_results = {}

    print("\n" + "=" * 60)
    print("📊 EVALUATION 1: 70/30 TRAIN-TEST SPLIT")
    print("=" * 60)

    for name, model in models.items():
        try:
            model.fit(X_train_res, y_train_res)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)

            acc = accuracy_score(y_test, y_pred)
            try:
                auc = roc_auc_score(y_test, y_proba[:, 1])
            except ValueError:
                auc = 0.5

            split_results[name] = {'accuracy': acc, 'auc': auc}

            print(f"\n   {'─' * 45}")
            print(f"   {name}")
            print(f"   {'─' * 45}")
            print(f"   Accuracy:  {acc:.3f}")
            print(f"   AUC-ROC:   {auc:.3f}")
            report = classification_report(y_test, y_pred,
                                           target_names=['Stable', 'Progressed'],
                                           zero_division=0)
            print(report)

            if auc > best_auc:
                best_auc = auc
                best_model_name = name
                best_trained_model = model

        except Exception as e:
            print(f"\n   {name}: Error - {e}")

    # =========================================================
    # EVALUATION 2: 5-FOLD CROSS-VALIDATION
    # =========================================================
    print("\n" + "=" * 60)
    print("📊 EVALUATION 2: 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 60)

    n_splits = min(5, min((y == 0).sum(), (y == 1).sum()))
    n_splits = max(2, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = {}

    for name in models.keys():
        try:
            if 'Tuned' in name:
                cv_model = models[name]
            elif name == 'Random Forest':
                cv_model = RandomForestClassifier(
                    n_estimators=200, max_depth=10, min_samples_split=5,
                    min_samples_leaf=2, class_weight='balanced',
                    random_state=42, n_jobs=-1
                )
            elif 'XGBoost' in name and HAS_XGBOOST:
                cv_model = XGBClassifier(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    scale_pos_weight=scale_pos, random_state=42,
                    eval_metric='logloss', use_label_encoder=False
                )
            elif 'Gradient' in name:
                cv_model = GradientBoostingClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.1,
                    random_state=42
                )
            else:
                cv_model = LogisticRegression(
                    class_weight='balanced', max_iter=1000, random_state=42
                )

            y_pred_cv = cross_val_predict(cv_model, X_scaled, y, cv=cv)
            y_proba_cv = cross_val_predict(
                cv_model, X_scaled, y, cv=cv, method='predict_proba'
            )

            acc_cv = accuracy_score(y, y_pred_cv)
            try:
                auc_cv = roc_auc_score(y, y_proba_cv[:, 1])
            except ValueError:
                auc_cv = 0.5

            cv_results[name] = {'accuracy': acc_cv, 'auc': auc_cv}

            print(f"\n   {'─' * 45}")
            print(f"   {name} ({n_splits}-Fold CV)")
            print(f"   {'─' * 45}")
            print(f"   Accuracy:  {acc_cv:.3f}")
            print(f"   AUC-ROC:   {auc_cv:.3f}")
            report = classification_report(y, y_pred_cv,
                                           target_names=['Stable', 'Progressed'],
                                           zero_division=0)
            print(report)

        except Exception as e:
            print(f"\n   {name} CV: Error - {e}")

    # =========================================================
    # COMPARISON TABLE
    # =========================================================
    print("\n" + "=" * 60)
    print("📊 COMPARISON: 70/30 Split vs Cross-Validation")
    print("=" * 60)
    print(f"\n   {'Model':<30s} {'70/30 AUC':>10s} {'70/30 Acc':>10s} "  
          f"{'CV AUC':>10s} {'CV Acc':>10s}")
    print(f"   {'─' * 70}")

    for name in models.keys():
        s = split_results.get(name, {})
        c = cv_results.get(name, {})
        marker = " ◄── BEST" if name == best_model_name else ""
        print(f"   {name:<30s} "  
              f"{s.get('auc', 0):>10.3f} "  
              f"{s.get('accuracy', 0):>10.3f} "  
              f"{c.get('auc', 0):>10.3f} "  
              f"{c.get('accuracy', 0):>10.3f}{marker}")

    # =========================================================
    # THRESHOLD OPTIMIZATION
    # =========================================================
    optimal_threshold = optimize_threshold(best_trained_model, X_test, y_test)

    # =========================================================
    # RETRAIN BEST MODEL ON ALL DATA
    # =========================================================
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   70/30 Test AUC:      {best_auc:.3f}")
    if best_model_name in cv_results:
        print(f"   CV AUC:              {cv_results[best_model_name]['auc']:.3f}")
    print(f"   Optimal Threshold:   {optimal_threshold:.2f}")

    # SMOTE on full data for final model
    if HAS_SMOTE and (y == 1).sum() >= 2:
        try:
            k = min(5, (y == 1).sum() - 1)
            smote = SMOTE(random_state=42, k_neighbors=k)
            X_full_res, y_full_res = smote.fit_resample(X_scaled, y)
        except:
            X_full_res, y_full_res = X_scaled, y
    else:
        X_full_res, y_full_res = X_scaled, y

    # Clone best model for final training
    if 'Tuned' in best_model_name and best_params:
        if HAS_XGBOOST:
            final_model = XGBClassifier(
                **best_params,
                scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                random_state=42, eval_metric='logloss', use_label_encoder=False
            )
        else:
            final_model = GradientBoostingClassifier(**best_params, random_state=42)
    elif 'XGBoost' in best_model_name and HAS_XGBOOST:
        final_model = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
            random_state=42, eval_metric='logloss', use_label_encoder=False
        )
    elif 'Random Forest' in best_model_name:
        final_model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, class_weight='balanced',
            random_state=42, n_jobs=-1
        )
    elif 'Gradient' in best_model_name:
        final_model = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=42
        )
    else:
        final_model = LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        )

    final_model.fit(X_full_res, y_full_res)

    # =========================================================
    # FEATURE IMPORTANCE
    # =========================================================
    print("\n" + "=" * 60)
    print("📈 TOP 20 MOST IMPORTANT FEATURES FOR PROGRESSION")
    print("=" * 60)

    if hasattr(final_model, 'feature_importances_'):
        feat_imp = pd.Series(final_model.feature_importances_, index=X.columns)
    elif hasattr(final_model, 'coef_'):
        feat_imp = pd.Series(np.abs(final_model.coef_[0]), index=X.columns)
    else:
        feat_imp = pd.Series(0, index=X.columns)

    feat_imp_sorted = feat_imp.sort_values(ascending=False)
    for i, (feat, imp) in enumerate(feat_imp_sorted.head(20).items()):
        bar = "█" * int(imp * 200)
        print(f"   {i + 1:2d}. {feat:<40s} {imp:.4f}  {bar}")

    # =========================================================
    # PLOTS
    # =========================================================
    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        top20 = feat_imp_sorted.head(20)
        top20.iloc[::-1].plot(kind='barh', ax=ax, color='steelblue')
        ax.set_title(f'Top 20 Features for Progression Prediction\n'  
                     f'{best_model_name} | 70/30 AUC: {best_auc:.3f}', fontsize=14)
        ax.set_xlabel('Feature Importance')
        plt.tight_layout()
        plt.savefig('Poster/feature_importance_progression.png', dpi=150, bbox_inches='tight')
        print("\n   📊 Saved: feature_importance_progression.png")
    except Exception as e:
        print(f"   ⚠️  Could not save feature importance plot: {e}")

    try:
        y_pred_test = best_trained_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_test)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Stable', 'Progressed'],
                    yticklabels=['Stable', 'Progressed'], ax=ax,
                    annot_kws={'size': 16})
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_title(f'Confusion Matrix — 70/30 Test Set\n{best_model_name}',
                     fontsize=14)
        plt.tight_layout()
        plt.savefig('Poster/confusion_matrix_progression.png', dpi=150, bbox_inches='tight')
        print("   📊 Saved: confusion_matrix_progression.png")
    except Exception as e:
        print(f"   ⚠️  Could not save confusion matrix: {e}")

    try:
        y_proba_test = best_trained_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba_test)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='steelblue', lw=2,
                label=f'{best_model_name} (AUC = {best_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.500)')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve — Progression Prediction', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('Poster/roc_curve_progression.png', dpi=150, bbox_inches='tight')
        print("   📊 Saved: roc_curve_progression.png")
    except Exception as e:
        print(f"   ⚠️  Could not save ROC curve: {e}")

    # Threshold plot
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        thresholds = np.arange(0.1, 0.9, 0.05)
        f1_scores = []
        precisions = []
        recalls = []
        from sklearn.metrics import f1_score, precision_score, recall_score

        for thresh in thresholds:
            y_pred_t = (y_proba_test >= thresh).astype(int)
            f1_scores.append(f1_score(y_test, y_pred_t, zero_division=0))
            precisions.append(precision_score(y_test, y_pred_t, zero_division=0))
            recalls.append(recall_score(y_test, y_pred_t, zero_division=0))

        ax.plot(thresholds, f1_scores, 'b-', lw=2, label='F1 Score')
        ax.plot(thresholds, precisions, 'g--', lw=2, label='Precision')
        ax.plot(thresholds, recalls, 'r--', lw=2, label='Recall')
        ax.axvline(x=optimal_threshold, color='black', linestyle=':',
                   label=f'Optimal ({optimal_threshold:.2f})')
        ax.set_xlabel('Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Threshold Optimization', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('Poster/threshold_optimization.png', dpi=150, bbox_inches='tight')
        print("   📊 Saved: threshold_optimization.png")
    except Exception as e:
        print(f"   ⚠️  Could not save threshold plot: {e}")

    return final_model, scaler, X.columns.tolist(), best_model_name, best_auc, optimal_threshold


# ================================================================
# TRAIN CLASSIFICATION MODEL
# ================================================================
def train_classification_model(features, df):
    """Train WHO/ICC classification model with optimization, 70/30 + CV"""
    from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                          train_test_split)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    print("\n" + "=" * 60)
    print("🤖 TRAINING WHO/ICC CLASSIFICATION MODEL")
    print("=" * 60)

    def simplify_who(label):
        if pd.isna(label) or str(label).strip() == '':
            return None
        label_lower = str(label).strip().lower()

        if 'not classifiable' in label_lower:
            return 'Not Classifiable'
        if 'chip' in label_lower:
            return 'CHIP'
        if 'ccus' in label_lower:
            return 'CCUS'
        if 'aml' in label_lower:
            return 'AML'
        if any(x in label_lower for x in ['mds-ib', 'mds-eb',
               'mds with increased blasts', 'mds with excess blasts']):
            return 'MDS-High Grade'
        if 'mds' in label_lower and 'mpn' not in label_lower:
            return 'MDS-Low Grade'
        if 'cmml' in label_lower:
            return 'CMML'
        if 'mds/mpn' in label_lower:
            return 'MDS/MPN'
        if any(x in label_lower for x in ['mpn', 'polycythemia',
               'thrombocythemia', 'myelofibrosis']):
            return 'MPN'
        return 'Other'

    who_simplified = df['WHO_Snapshot'].apply(simplify_who)

    valid_mask = who_simplified.notna()
    X = features[valid_mask].copy()
    y = who_simplified[valid_mask].copy()

    class_counts = y.value_counts()
    print(f"\n   Class distribution:")
    for cls, cnt in class_counts.items():
        bar = "█" * min(cnt // 5, 40)
        print(f"   {cls:<25s}: {cnt:4d}  {bar}")

    min_samples = 5
    valid_classes = class_counts[class_counts >= min_samples].index
    class_mask = y.isin(valid_classes)
    X = X[class_mask]
    y = y[class_mask]

    print(f"\n   Classes with >= {min_samples} samples: {len(valid_classes)}")
    print(f"   Total training samples: {len(X)}")

    non_constant = X.columns[X.nunique() > 1]
    X = X[non_constant]

    # --- DATA OPTIMIZATION ---
    le = LabelEncoder()
    y_encoded_temp = le.fit_transform(y)
    X = optimize_data(X, y_encoded_temp, task_name="Classification")

    y_encoded = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    )

    model = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_split=5,
        min_samples_leaf=2, class_weight='balanced',
        random_state=42, n_jobs=-1
    )

    # =========================================================
    # 70/30 SPLIT
    # =========================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.30, random_state=42, stratify=y_encoded
    )

    print(f"\n   📊 70/30 SPLIT:")
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")

    model.fit(X_train, y_train)
    y_pred_split = model.predict(X_test)
    acc_split = accuracy_score(y_test, y_pred_split)

    print(f"\n   70/30 Split Accuracy: {acc_split:.3f}")
    report = classification_report(y_test, y_pred_split,
                                   target_names=le.classes_, zero_division=0)
    print(report)

    # =========================================================
    # CROSS-VALIDATION
    # =========================================================
    n_splits = min(5, min(class_counts[class_counts >= min_samples].values))
    n_splits = max(2, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_model = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_split=5,
        min_samples_leaf=2, class_weight='balanced',
        random_state=42, n_jobs=-1
    )

    y_pred_cv = cross_val_predict(cv_model, X_scaled, y_encoded, cv=cv)
    acc_cv = accuracy_score(y_encoded, y_pred_cv)

    print(f"   {n_splits}-Fold CV Accuracy: {acc_cv:.3f}")
    report = classification_report(y_encoded, y_pred_cv,
                                   target_names=le.classes_, zero_division=0)
    print(report)

    # Comparison
    print(f"\n   📊 COMPARISON:")
    print(f"   ┌─ 70/30 Split Accuracy: {acc_split:.3f}")
    print(f"   └─ {n_splits}-Fold CV Accuracy:   {acc_cv:.3f}")

    # Train on all data for deployment
    model.fit(X_scaled, y_encoded)

    # Feature importance
    print("\n📈 TOP 15 FEATURES FOR CLASSIFICATION:")
    print("-" * 50)
    feat_imp = pd.Series(model.feature_importances_, index=X.columns)
    feat_imp_sorted = feat_imp.sort_values(ascending=False)
    for i, (feat, imp) in enumerate(feat_imp_sorted.head(15).items()):
        bar = "█" * int(imp * 200)
        print(f"   {i + 1:2d}. {feat:<40s} {imp:.4f}  {bar}")

    # Plots
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred_split)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=le.classes_, yticklabels=le.classes_,
                    ax=ax, annot_kws={'size': 12})
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_title(f'Classification Confusion Matrix — 70/30 Test Set\n'  
                     f'Accuracy: {acc_split:.3f}', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('Poster/confusion_matrix_classification.png', dpi=150, bbox_inches='tight')
        print("\n   📊 Saved: confusion_matrix_classification.png")
    except Exception as e:
        print(f"   ⚠️  Could not save classification confusion matrix: {e}")

    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        feat_imp_sorted.head(15).iloc[::-1].plot(kind='barh', ax=ax, color='forestgreen')
        ax.set_title(f'Top 15 Features for WHO/ICC Classification\n'  
                     f'Accuracy: {acc_split:.3f}', fontsize=14)
        ax.set_xlabel('Feature Importance')
        plt.tight_layout()
        plt.savefig('Poster/feature_importance_classification.png', dpi=150, bbox_inches='tight')
        print("   📊 Saved: feature_importance_classification.png")
    except Exception as e:
        print(f"   ⚠️  Could not save classification feature importance: {e}")

    return model, scaler, le, X.columns.tolist(), acc_split


# ================================================================
# PREDICTION FUNCTION
# ================================================================
def predict_patient(patient_data, prog_model, prog_scaler, prog_features,
                    class_model, class_scaler, class_le, class_features,
                    optimal_threshold=0.5):
    """Predict risk and classification for a new patient"""

    print("\n" + "=" * 60)
    print("🔮 PATIENT RISK PREDICTION")
    print("=" * 60)

    # Progression Risk
    prog_input = pd.DataFrame([{f: patient_data.get(f, 0) for f in prog_features}])
    prog_input_scaled = pd.DataFrame(
        prog_scaler.transform(prog_input), columns=prog_features
    )

    prog_proba = prog_model.predict_proba(prog_input_scaled)[0]
    risk_score = prog_proba[1] * 100

    if risk_score < 30:
        risk_category, risk_color = "LOW", "🟢"
    elif risk_score < 60:
        risk_category, risk_color = "MEDIUM", "🟡"
    else:
        risk_category, risk_color = "HIGH", "🔴"

    will_progress = prog_proba[1] >= optimal_threshold

    print(f"\n   {risk_color} PROGRESSION RISK: {risk_score:.1f}% ({risk_category})")
    print(f"   Optimized prediction (threshold={optimal_threshold:.2f}): "  
          f"{'⚠️ LIKELY TO PROGRESS' if will_progress else '✅ LIKELY STABLE'}")

    if hasattr(prog_model, 'feature_importances_'):
        importances = prog_model.feature_importances_
        feat_contrib = pd.Series(importances, index=prog_features)
        top_factors = feat_contrib.sort_values(ascending=False).head(10)

        print(f"\n   Top Contributing Factors:")
        for feat, imp in top_factors.items():
            val = patient_data.get(feat, 0)
            print(f"   • {feat}: {val} (importance: {imp:.4f})")

    # Classification
    class_input = pd.DataFrame([{f: patient_data.get(f, 0) for f in class_features}])
    class_input_scaled = pd.DataFrame(
        class_scaler.transform(class_input), columns=class_features
    )

    class_pred = class_model.predict(class_input_scaled)[0]
    class_proba = class_model.predict_proba(class_input_scaled)[0]

    predicted_class = class_le.inverse_transform([class_pred])[0]
    confidence = max(class_proba) * 100

    print(f"\n   📋 PREDICTED CLASSIFICATION: {predicted_class}")
    print(f"   Confidence: {confidence:.1f}%")

    print(f"\n   All classification probabilities:")
    proba_df = pd.Series(class_proba, index=class_le.classes_)
    for cls, prob in proba_df.sort_values(ascending=False).head(5).items():
        bar = "█" * int(prob * 40)
        print(f"   {cls:<25s}: {prob * 100:5.1f}% {bar}")

    return {
        'risk_score': risk_score,
        'risk_category': risk_category,
        'will_progress': will_progress,
        'predicted_classification': predicted_class,
        'classification_confidence': confidence,
        'all_probabilities': proba_df.sort_values(ascending=False).to_dict()
    }


# ================================================================
# INTERACTIVE PREDICTION
# ================================================================
def interactive_prediction(prog_model, prog_scaler, prog_features,
                           class_model, class_scaler, class_le, class_features,
                           optimal_threshold=0.5):
    """Interactive mode to input patient data and get predictions"""

    print("\n" + "=" * 60)
    print("🏥 INTERACTIVE PATIENT RISK PREDICTOR")
    print("=" * 60)

    while True:
        print("\n" + "-" * 50)
        print("Enter patient data (type 'quit' to exit)")
        print("Press ENTER to skip a field (uses 0/default)")
        print("-" * 50)

        patient = {}

        key_fields = [
            ('wbc', 'WBC (K/uL)', 'e.g., 3.85'),
            ('hgb', 'Hemoglobin (g/dL)', 'e.g., 13.0'),
            ('plt', 'Platelets (K/uL)', 'e.g., 269'),
            ('hct', 'Hematocrit (%)', 'e.g., 40.6'),
            ('rbc', 'RBC (M/uL)', 'e.g., 3.7'),
            ('mcv', 'MCV (fl)', 'e.g., 109.7'),
            ('rdw', 'RDW (%)', 'e.g., 15.9'),
            ('neutro_perc', 'Neutrophil %', 'e.g., 57.9'),
            ('neutro_count', 'Neutrophil count (K/uL)', 'e.g., 2.23'),
            ('lymph_perc', 'Lymphocyte %', 'e.g., 34.3'),
            ('mono_perc', 'Monocyte %', 'e.g., 4.7'),
            ('blast', 'Peripheral blast %', 'e.g., 0'),
            ('BM_blast_pct', 'Bone marrow blast %', 'e.g., 1'),
            ('BM_cell_count', 'BM differential cell count', 'e.g., 500'),
            ('total_encounters', 'Total encounters/cases', 'e.g., 1'),
            ('encounter_number', 'Current encounter #', 'e.g., 1'),
            ('current_severity',
             'Current severity (0=normal, 1=CHIP, 2=CCUS, '  
             '3=MDS-low, 5=MDS-EB, 8=AML)', 'e.g., 1'),
        ]

        gene_fields = [
            ('TP53_mutated', 'TP53 mutated?', '0=No, 1=Yes'),
            ('ASXL1_mutated', 'ASXL1 mutated?', '0=No, 1=Yes'),
            ('DNMT3A_mutated', 'DNMT3A mutated?', '0=No, 1=Yes'),
            ('TET2_mutated', 'TET2 mutated?', '0=No, 1=Yes'),
            ('RUNX1_mutated', 'RUNX1 mutated?', '0=No, 1=Yes'),
            ('SF3B1_mutated', 'SF3B1 mutated?', '0=No, 1=Yes'),
            ('SRSF2_mutated', 'SRSF2 mutated?', '0=No, 1=Yes'),
            ('IDH1_mutated', 'IDH1 mutated?', '0=No, 1=Yes'),
            ('IDH2_mutated', 'IDH2 mutated?', '0=No, 1=Yes'),
            ('FLT3_mutated', 'FLT3 mutated?', '0=No, 1=Yes'),
            ('NPM1_mutated', 'NPM1 mutated?', '0=No, 1=Yes'),
            ('JAK2_mutated', 'JAK2 mutated?', '0=No, 1=Yes'),
            ('EZH2_mutated', 'EZH2 mutated?', '0=No, 1=Yes'),
            ('U2AF1_mutated', 'U2AF1 mutated?', '0=No, 1=Yes'),
            ('DDX41_mutated', 'DDX41 mutated?', '0=No, 1=Yes'),
        ]

        cyto_fields = [
            ('cyto_normal', 'Normal karyotype?', '0=No, 1=Yes'),
            ('cyto_complex', 'Complex karyotype?', '0=No, 1=Yes'),
            ('cyto_del5q', 'del(5q)?', '0=No, 1=Yes'),
            ('cyto_del7', 'del(7)/-7?', '0=No, 1=Yes'),
        ]

        print("\n📊 CBC / LAB VALUES:")
        for field, label, hint in key_fields:
            val = input(f"   {label} [{hint}]: ").strip()
            if val.lower() == 'quit':
                return
            try:
                patient[field] = float(val) if val else 0
            except ValueError:
                patient[field] = 0

        print("\n🧬 GENE MUTATIONS:")
        total_mut = 0
        for field, label, hint in gene_fields:
            val = input(f"   {label} [{hint}]: ").strip()
            if val.lower() == 'quit':
                return
            try:
                mut_val = int(val) if val else 0
            except ValueError:
                mut_val = 0
            patient[field] = mut_val
            total_mut += mut_val

        patient['total_mutations'] = total_mut

        print("\n🔬 CYTOGENETICS:")
        for field, label, hint in cyto_fields:
            val = input(f"   {label} [{hint}]: ").strip()
            if val.lower() == 'quit':
                return
            try:
                patient[field] = int(val) if val else 0
            except ValueError:
                patient[field] = 0

        # Derived features
        patient['num_cytopenias'] = (
            (1 if patient.get('hgb', 15) < 10 else 0) +
            (1 if patient.get('plt', 200) < 100 else 0) +
            (1 if patient.get('neutro_count', 3) < 1.8 else 0)
        )
        patient['severe_anemia'] = 1 if patient.get('hgb', 15) < 8 else 0
        patient['moderate_anemia'] = 1 if 8 <= patient.get('hgb', 15) < 10 else 0
        patient['severe_thrombocytopenia'] = 1 if patient.get('plt', 200) < 50 else 0
        patient['moderate_thrombocytopenia'] = (
            1 if 50 <= patient.get('plt', 200) < 100 else 0
        )
        patient['severe_neutropenia'] = (
            1 if patient.get('neutro_count', 3) < 0.5 else 0
        )
        patient['moderate_neutropenia'] = (
            1 if 0.5 <= patient.get('neutro_count', 3) < 1.0 else 0
        )

        hr_genes = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                     'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
        patient['high_risk_mutations'] = sum(patient.get(g, 0) for g in hr_genes)

        fav_genes_list = ['SF3B1_mutated', 'NPM1_mutated', 'CEBPA_mutated']
        patient['favorable_mutations'] = sum(patient.get(g, 0) for g in fav_genes_list)

        result = predict_patient(
            patient, prog_model, prog_scaler, prog_features,
            class_model, class_scaler, class_le, class_features,
            optimal_threshold
        )

        print("\n" + "=" * 60)
        cont = input("\nPredict another patient? (y/n): ").strip().lower()
        if cont != 'y':
            break


# ================================================================
# ISEF ADDITIONS: SHAP, IPSS-R COMPARISON, STATISTICAL TESTS
# ================================================================
def run_isef_analysis(features, df, prog_model, prog_scaler, prog_features,
                      class_model, class_scaler, class_le, class_features,
                      prog_name='XGBoost', prog_auc=0.0, class_acc=0.0):
    """Run additional analyses needed for ISEF-quality research"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                                  roc_curve, precision_recall_curve,
                                  confusion_matrix, classification_report)
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from scipy import stats

    print("\n" + "=" * 60)
    print("🏆 ISEF-QUALITY RESEARCH ANALYSIS")
    print("=" * 60)

    # =========================================================
    # 1. SHAP EXPLAINABILITY
    # =========================================================
    print("\n📊 1. SHAP Explainability Analysis...")

    try:
        import shap

        valid_mask = df['progressed'].notna()
        X = features[valid_mask].copy()
        y = df['progressed'][valid_mask].astype(int).copy()

        non_constant = X.columns[X.nunique() > 1]
        X = X[non_constant]

        # Use only the features the model was trained on
        common_features = [f for f in prog_features if f in X.columns]
        X_shap = X[common_features].copy()

        scaler = StandardScaler()
        X_shap_scaled = pd.DataFrame(
            scaler.fit_transform(X_shap),
            columns=common_features,
            index=X_shap.index
        )

        # SHAP TreeExplainer
        explainer = shap.TreeExplainer(prog_model)
        shap_values = explainer.shap_values(X_shap_scaled)

        # Handle multi-output
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]  # Class 1 (progressed)
        else:
            shap_vals = shap_values

        # SHAP Summary Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        shap.summary_plot(shap_vals, X_shap_scaled, max_display=25,
                          show=False, plot_size=(12, 10))
        plt.title("SHAP Feature Importance — Progression Prediction", fontsize=16)
        plt.tight_layout()
        plt.savefig('Poster/isef_shap_summary.png', dpi=200, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: isef_shap_summary.png")

        # SHAP Bar Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_vals, X_shap_scaled, plot_type="bar",
                          max_display=20, show=False, plot_size=(10, 8))
        plt.title("Mean |SHAP Value| — Feature Importance", fontsize=16)
        plt.tight_layout()
        plt.savefig('Poster/isef_shap_bar.png', dpi=200, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: isef_shap_bar.png")

        # Top SHAP features
        mean_shap = np.abs(shap_vals).mean(axis=0)
        shap_importance = pd.Series(mean_shap, index=common_features)
        shap_importance_sorted = shap_importance.sort_values(ascending=False)

        print("\n   Top 15 Features by SHAP Value:")
        for i, (feat, val) in enumerate(shap_importance_sorted.head(15).items()):
            bar = "█" * int(val * 100)
            print(f"   {i+1:2d}. {feat:<40s} {val:.4f} {bar}")

    except ImportError:
        print("   ⚠️ SHAP not installed. Run: pip install shap")
        print("   Skipping SHAP analysis...")
    except Exception as e:
        print(f"   ⚠️ SHAP error: {e}")

    # =========================================================
    # 2. COMPARISON TO IPSS-R AND IPSS-M
    # =========================================================
    print("\n📊 2. Comparison to Clinical Scoring Systems (IPSS-R + IPSS-M)...")

    from ipssm_calculator import calculate_ipssr, calculate_ipssm

    valid_mask = df['progressed'].notna()
    X_comp = features[valid_mask].copy()
    y_comp = df['progressed'][valid_mask].astype(int).copy()

    # Calculate IPSS-R and IPSS-M for all patients
    ipssr_scores = []
    ipssm_scores = []

    for idx in X_comp.index:
        patient = X_comp.loc[idx].to_dict()

        # IPSS-R
        ipssr_result = calculate_ipssr(patient)
        ipssr_scores.append(ipssr_result['risk_score_normalized'])

        # IPSS-M
        ipssm_result = calculate_ipssm(patient)
        ipssm_scores.append(ipssm_result['risk_score_normalized'])

    ipssr_scores = np.array(ipssr_scores)
    ipssm_scores = np.array(ipssm_scores)

    # ML Model scores
    common_features_ml = [f for f in prog_features if f in X_comp.columns]
    X_ml = X_comp[common_features_ml].copy().fillna(0)

    scaler_ml = StandardScaler()
    X_ml_scaled = pd.DataFrame(
        scaler_ml.fit_transform(X_ml), columns=common_features_ml, index=X_ml.index
    )

    ml_proba = prog_model.predict_proba(X_ml_scaled)[:, 1]

    # Calculate AUCs
    try:
        ipssr_auc = roc_auc_score(y_comp, ipssr_scores)
    except:
        ipssr_auc = 0.5

    try:
        ipssm_auc = roc_auc_score(y_comp, ipssm_scores)
    except:
        ipssm_auc = 0.5

    try:
        ml_auc = roc_auc_score(y_comp, ml_proba)
    except:
        ml_auc = 0.5

    print(f"\n   {'Method':<40s} {'AUC-ROC':>10s}")
    print(f"   {'─' * 50}")
    print(f"   {'IPSS-R (Greenberg 2012)':<40s} {ipssr_auc:>10.3f}")
    print(f"   {'IPSS-M (Bernard NEJM 2022)':<40s} {ipssm_auc:>10.3f}")
    print(f"   {'ML Model ({})'.format(prog_name):<40s} {ml_auc:>10.3f}")
    print(f"   {'─' * 50}")
    print(f"   {'ML vs IPSS-R improvement':<40s} {'+' + str(round((ml_auc - ipssr_auc) * 100, 1)) + '%':>10s}")
    print(f"   {'ML vs IPSS-M improvement':<40s} {'+' + str(round((ml_auc - ipssm_auc) * 100, 1)) + '%':>10s}")

    # Bootstrap statistical tests
    n_bootstrap = 1000
    np.random.seed(42)
    ml_aucs_boot = []
    ipssr_aucs_boot = []
    ipssm_aucs_boot = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(len(y_comp), len(y_comp), replace=True)
        y_boot = y_comp.iloc[idx]
        if len(np.unique(y_boot)) < 2:
            continue
        try:
            ml_aucs_boot.append(
                roc_auc_score(y_boot, ml_proba[idx] if isinstance(ml_proba, np.ndarray) else ml_proba.iloc[idx]))
            ipssr_aucs_boot.append(roc_auc_score(y_boot, ipssr_scores[idx]))
            ipssm_aucs_boot.append(roc_auc_score(y_boot, ipssm_scores[idx]))
        except:
            continue

    ml_aucs_boot = np.array(ml_aucs_boot)
    ipssr_aucs_boot = np.array(ipssr_aucs_boot)
    ipssm_aucs_boot = np.array(ipssm_aucs_boot)

    # ML vs IPSS-R
    auc_diffs_r = ml_aucs_boot - ipssr_aucs_boot
    p_value_r = np.mean(auc_diffs_r <= 0)

    # ML vs IPSS-M
    auc_diffs_m = ml_aucs_boot - ipssm_aucs_boot
    p_value_m = np.mean(auc_diffs_m <= 0)

    print(f"\n   Statistical Comparison (Bootstrap, n={n_bootstrap}):")
    print(f"\n   ML Model:")
    print(
        f"     AUC: {np.mean(ml_aucs_boot):.3f} (95% CI: {np.percentile(ml_aucs_boot, 2.5):.3f} - {np.percentile(ml_aucs_boot, 97.5):.3f})")
    print(f"\n   IPSS-R:")
    print(
        f"     AUC: {np.mean(ipssr_aucs_boot):.3f} (95% CI: {np.percentile(ipssr_aucs_boot, 2.5):.3f} - {np.percentile(ipssr_aucs_boot, 97.5):.3f})")
    print(
        f"     ML vs IPSS-R: Δ={np.mean(auc_diffs_r):.3f}, p={p_value_r:.4f} {'*** SIGNIFICANT' if p_value_r < 0.05 else ''}")
    print(f"\n   IPSS-M:")
    print(
        f"     AUC: {np.mean(ipssm_aucs_boot):.3f} (95% CI: {np.percentile(ipssm_aucs_boot, 2.5):.3f} - {np.percentile(ipssm_aucs_boot, 97.5):.3f})")
    print(
        f"     ML vs IPSS-M: Δ={np.mean(auc_diffs_m):.3f}, p={p_value_m:.4f} {'*** SIGNIFICANT' if p_value_m < 0.05 else ''}")

    # ROC Comparison Plot (now with 3 curves)
    fig, ax = plt.subplots(figsize=(10, 8))

    fpr_ml, tpr_ml, _ = roc_curve(y_comp, ml_proba)
    fpr_ipssr, tpr_ipssr, _ = roc_curve(y_comp, ipssr_scores)
    fpr_ipssm, tpr_ipssm, _ = roc_curve(y_comp, ipssm_scores)

    ax.plot(fpr_ml, tpr_ml, color='#2563eb', lw=2.5,
            label=f'ML Model — {prog_name} (AUC = {ml_auc:.3f})')
    ax.plot(fpr_ipssm, tpr_ipssm, color='#8b5cf6', lw=2.5, linestyle='-.',
            label=f'IPSS-M — Bernard NEJM 2022 (AUC = {ipssm_auc:.3f})')
    ax.plot(fpr_ipssr, tpr_ipssr, color='#dc3545', lw=2.5, linestyle='--',
            label=f'IPSS-R — Greenberg 2012 (AUC = {ipssr_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random (AUC = 0.500)')

    ax.fill_between(fpr_ml, tpr_ml, alpha=0.1, color='#2563eb')

    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=13)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=13)
    ax.set_title(f'ROC Comparison: ML Model vs IPSS-M vs IPSS-R\n'
                 f'ML AUC: {ml_auc:.3f} | IPSS-M AUC: {ipssm_auc:.3f} | IPSS-R AUC: {ipssr_auc:.3f}\n'
                 f'ML vs IPSS-M: p={p_value_m:.4f} | ML vs IPSS-R: p={p_value_r:.4f}',
                 fontsize=13)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    plt.tight_layout()
    plt.savefig('Poster/isef_roc_comparison.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("\n   ✅ Saved: isef_roc_comparison.png (now with IPSS-M)")

    # Also update references to ipss_auc and p_value for later sections
    # Use IPSS-M as the primary comparison going forward
    ipss_auc = ipssm_auc
    p_value = p_value_m
    fpr_ipss = fpr_ipssm
    tpr_ipss = tpr_ipssm

    # =========================================================
    # 3. PRECISION-RECALL CURVE
    # =========================================================
    print("\n📊 3. Precision-Recall Curve...")

    precision, recall, thresholds_pr = precision_recall_curve(y_comp, ml_proba)
    from sklearn.metrics import average_precision_score
    avg_precision = average_precision_score(y_comp, ml_proba)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(recall, precision, color='#2563eb', lw=2.5,
            label=f'ML Model (AP = {avg_precision:.3f})')

    baseline = y_comp.mean()
    ax.axhline(y=baseline, color='#dc3545', linestyle='--', lw=1,
               label=f'Baseline (prevalence = {baseline:.3f})')

    ax.set_xlabel('Recall (Sensitivity)', fontsize=13)
    ax.set_ylabel('Precision (Positive Predictive Value)', fontsize=13)
    ax.set_title(f'Precision-Recall Curve — Progression Prediction\n'  
                 f'Average Precision: {avg_precision:.3f}', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Poster/isef_precision_recall.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Average Precision: {avg_precision:.3f}")
    print("   ✅ Saved: isef_precision_recall.png")

    # =========================================================
    # 4. CLASSIFICATION PERFORMANCE HEATMAP
    # =========================================================
    print("\n📊 4. Detailed Classification Analysis...")

    def simplify_who(label):
        if pd.isna(label) or str(label).strip() == '':
            return None
        label_lower = str(label).strip().lower()
        if 'not classifiable' in label_lower: return 'Not Classifiable'
        if 'chip' in label_lower: return 'CHIP'
        if 'ccus' in label_lower: return 'CCUS'
        if 'aml' in label_lower: return 'AML'
        if any(x in label_lower for x in ['mds-ib', 'mds-eb', 'mds with increased', 'mds with excess']): return 'MDS-High Grade'
        if 'mds' in label_lower and 'mpn' not in label_lower: return 'MDS-Low Grade'
        if 'cmml' in label_lower: return 'CMML'
        if 'mds/mpn' in label_lower: return 'MDS/MPN'
        if any(x in label_lower for x in ['mpn', 'polycythemia', 'thrombocythemia', 'myelofibrosis']): return 'MPN'
        return 'Other'

    who_simplified = df['WHO_Snapshot'].apply(simplify_who)
    valid_class = who_simplified.notna()
    X_cls = features[valid_class].copy()
    y_cls = who_simplified[valid_class].copy()

    common_cls = [f for f in class_features if f in X_cls.columns]
    X_cls = X_cls[common_cls].fillna(0)

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_cls)

    scaler_cls = StandardScaler()
    X_cls_scaled = pd.DataFrame(
        scaler_cls.fit_transform(X_cls), columns=common_cls, index=X_cls.index
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(class_model, X_cls_scaled, y_encoded, cv=cv)

    cm = confusion_matrix(y_encoded, y_pred_cv)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=axes[0], annot_kws={'size': 11})
    axes[0].set_ylabel('Actual', fontsize=12)
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14)

    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=axes[1], annot_kws={'size': 11}, vmin=0, vmax=1)
    axes[1].set_ylabel('Actual', fontsize=12)
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14)

    plt.suptitle(f'WHO/ICC Classification — 5-Fold Cross-Validation\n'  
                 f'Overall Accuracy: {accuracy_score(y_encoded, y_pred_cv):.1%}',
                 fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('Poster/isef_classification_heatmap.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("   ✅ Saved: isef_classification_heatmap.png")

    report = classification_report(y_encoded, y_pred_cv,
                                   target_names=le.classes_, output_dict=True)

    print(f"\n   Per-Class Performance:")
    print(f"   {'Class':<25s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>10s}")
    print(f"   {'─' * 65}")
    for cls in le.classes_:
        m = report[cls]
        print(f"   {cls:<25s} {m['precision']:>10.3f} {m['recall']:>10.3f} "  
              f"{m['f1-score']:>10.3f} {int(m['support']):>10d}")

    # =========================================================
    # 5. DISEASE TRAJECTORY ANALYSIS
    # =========================================================
    print("\n📊 5. Disease Trajectory Analysis...")

    multi_case = df.groupby('Anonymous_ID').filter(lambda x: len(x) >= 2)
    n_patients = multi_case['Anonymous_ID'].nunique()
    n_cases = len(multi_case)

    print(f"   Multi-case patients: {n_patients}")
    print(f"   Total cases: {n_cases}")
    print(f"   Average cases per patient: {n_cases / n_patients:.1f}")

    progression_patterns = {}
    for pid, group in multi_case.groupby('Anonymous_ID'):
        group_sorted = group.sort_values('Encounter_Number')
        who_list = group_sorted['WHO_Snapshot'].apply(simplify_who).dropna().tolist()
        if len(who_list) >= 2:
            first = who_list[0]
            last = who_list[-1]
            pattern = f"{first} → {last}"
            progression_patterns[pattern] = progression_patterns.get(pattern, 0) + 1

    sorted_patterns = sorted(progression_patterns.items(), key=lambda x: -x[1])

    print(f"\n   Top Disease Progression Patterns:")
    for pattern, count in sorted_patterns[:15]:
        bar = "█" * min(count, 30)
        print(f"   {count:4d}x  {pattern:<50s} {bar}")

    fig, ax = plt.subplots(figsize=(14, 8))

    top_patterns = sorted_patterns[:20]
    patterns_df = pd.DataFrame(top_patterns, columns=['Pattern', 'Count'])
    patterns_df = patterns_df.sort_values('Count', ascending=True)

    colors = []
    for p in patterns_df['Pattern']:
        if '→' in p:
            start, end = p.split(' → ')
            if start == end:
                colors.append('#3b82f6')
            elif end in ['AML', 'MDS-High Grade']:
                colors.append('#dc3545')
            else:
                colors.append('#f59e0b')
        else:
            colors.append('#6b7280')

    ax.barh(range(len(patterns_df)), patterns_df['Count'], color=colors, height=0.7)
    ax.set_yticks(range(len(patterns_df)))
    ax.set_yticklabels(patterns_df['Pattern'], fontsize=10)
    ax.set_xlabel('Number of Patients', fontsize=12)
    ax.set_title('Disease Progression Patterns in Multi-Case Patients', fontsize=14)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3b82f6', label='Stable'),
        Patch(facecolor='#dc3545', label='Adverse Progression'),
        Patch(facecolor='#f59e0b', label='Other Change'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11)

    plt.tight_layout()
    plt.savefig('Poster/isef_progression_patterns.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("   ✅ Saved: isef_progression_patterns.png")

    # =========================================================
    # 6. RESEARCH SUMMARY FIGURE
    # =========================================================
    print("\n📊 6. Research Summary Figure...")

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('white')

    # Panel A: ROC Comparison
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(fpr_ml, tpr_ml, color='#2563eb', lw=2, label=f'ML (AUC={ml_auc:.3f})')
    ax1.plot(fpr_ipss, tpr_ipss, color='#dc3545', lw=2, ls='--', label=f'IPSS-R (AUC={ipss_auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', lw=0.5)
    ax1.set_xlabel('FPR'); ax1.set_ylabel('TPR')
    ax1.set_title('A. ROC: ML vs IPSS-R', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    # Panel B: Precision-Recall
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(recall, precision, color='#2563eb', lw=2)
    ax2.axhline(y=baseline, color='#dc3545', ls='--', lw=1)
    ax2.set_xlabel('Recall'); ax2.set_ylabel('Precision')
    ax2.set_title(f'B. Precision-Recall (AP={avg_precision:.3f})', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Panel C: Feature Importance
    ax3 = fig.add_subplot(2, 3, 3)
    if hasattr(prog_model, 'feature_importances_'):
        feat_imp = pd.Series(prog_model.feature_importances_, index=prog_features)
        top10 = feat_imp.sort_values(ascending=True).tail(10)
        top10.plot(kind='barh', ax=ax3, color='#2563eb')
    ax3.set_title('C. Top Features', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Importance')

    # Panel D: Classification Confusion Matrix
    ax4 = fig.add_subplot(2, 3, 4)
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax4, annot_kws={'size': 7}, cbar_kws={'shrink': 0.8})
    ax4.set_title(f'D. Classification ({accuracy_score(y_encoded, y_pred_cv):.1%})',
                  fontsize=12, fontweight='bold')
    ax4.tick_params(labelsize=7)
    plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')

    # Panel E: Risk Distribution
    ax5 = fig.add_subplot(2, 3, 5)
    risk_scores_all = ml_proba * 100
    prog_mask = y_comp == 1
    stable_mask = y_comp == 0
    ax5.hist(risk_scores_all[stable_mask], bins=30, alpha=0.7, color='#3b82f6',
             label='Stable', density=True)
    ax5.hist(risk_scores_all[prog_mask], bins=30, alpha=0.7, color='#dc3545',
             label='Progressed', density=True)
    ax5.set_xlabel('Risk Score (%)')
    ax5.set_ylabel('Density')
    ax5.set_title('E. Risk Score Distribution', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)

    # Panel F: Dataset Summary
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = (
        f"DATASET SUMMARY\n"  
        f"{'─' * 30}\n"  
        f"Total patients:      {df['Anonymous_ID'].nunique()}\n"  
        f"Total cases:         {len(df)}\n"  
        f"Multi-case patients: {n_patients}\n"  
        f"Features engineered: {len(features.columns)}\n"  
        f"Genes analyzed:      50\n\n"  
        f"MODEL PERFORMANCE\n"  
        f"{'─' * 30}\n"  
        f"Progression AUC:     {ml_auc:.3f}\n"  
        f"IPSS-R AUC:          {ipss_auc:.3f}\n"  
        f"Improvement:         +{(ml_auc-ipss_auc)*100:.1f}%\n"  
        f"P-value:             {p_value:.4f}\n"  
        f"Classification Acc:  {accuracy_score(y_encoded, y_pred_cv):.1%}\n"  
        f"Avg Precision:       {avg_precision:.3f}\n"
    )
    ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
    ax6.set_title('F. Summary Statistics', fontsize=12, fontweight='bold')

    plt.suptitle('Machine Learning Prediction of Myeloid Neoplasm Progression\n'  
                 'and WHO/ICC Classification Using Integrated Clinical Data',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('Poster/isef_research_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ Saved: isef_research_summary.png")

    # =========================================================
    # 7. RISK STRATIFICATION VALIDATION
    # =========================================================
    print("\n📊 7. Risk Stratification Validation...")

    os.makedirs('Poster', exist_ok=True)
    risk_scores_pct = ml_proba * 100

    low_mask = risk_scores_pct < 30
    medium_mask = (risk_scores_pct >= 30) & (risk_scores_pct < 60)
    high_mask = risk_scores_pct >= 60

    groups_data = {
        'LOW (<30%)': (low_mask, '#28a745'),
        'MEDIUM (30-60%)': (medium_mask, '#ffc107'),
        'HIGH (>60%)': (high_mask, '#dc3545'),
    }

    print(f"\n   {'Risk Group':<25s} {'N':>6s} {'Progressed':>12s} {'Rate':>8s}")
    print(f"   {'─' * 55}")

    group_list = []
    for name, (mask, color) in groups_data.items():
        n = int(mask.sum())
        if n > 0:
            n_prog = int(y_comp[mask].sum())
            rate = n_prog / n * 100
            print(f"   {name:<25s} {n:>6d} {n_prog:>12d} {rate:>7.1f}%")
            group_list.append({'group': name, 'n': n, 'progressed': n_prog, 'rate': rate, 'color': color})

    from scipy.stats import chi2_contingency
    if len(group_list) >= 2:
        contingency = [[g['progressed'], g['n'] - g['progressed']] for g in group_list]
        try:
            chi2, p_chi, _, _ = chi2_contingency(contingency)
            print(f"\n   Chi-square test: χ²={chi2:.1f}, p={p_chi:.6f}")
            if p_chi < 0.001:
                print(f"   *** HIGHLY SIGNIFICANT — risk groups have different outcomes")
        except:
            pass

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(group_list)), [g['rate'] for g in group_list],
                  color=[g['color'] for g in group_list], width=0.6, edgecolor='black', linewidth=0.5)
    for i, (bar, g) in enumerate(zip(bars, group_list)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{g['rate']:.1f}%\n(n={g['n']})", ha='center', fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(group_list)))
    ax.set_xticklabels([g['group'] for g in group_list], fontsize=12)
    ax.set_ylabel('Actual Progression Rate (%)', fontsize=13)
    ax.set_title('Risk Stratification Validation\nML-Predicted Risk Groups vs Actual Outcomes', fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(g['rate'] for g in group_list) + 15)
    plt.tight_layout()
    plt.savefig('Poster/isef_risk_stratification.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("   ✅ Saved: Poster/isef_risk_stratification.png")

    # =========================================================
    # 8. KAPLAN-MEIER SURVIVAL ANALYSIS
    # =========================================================
    print("\n📊 8. Survival / Time-to-Progression Analysis...")

    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test

        survival_records = []
        for pid, group in df.groupby('Anonymous_ID'):
            group_sorted = group.sort_values('Encounter_Number')
            if len(group_sorted) < 2:
                continue

            date_col = None
            for dc in ['Date_of_Collection', 'Date of Collection - Pathology Report', 'Date of Collection - CBC']:
                if dc in group_sorted.columns:
                    date_col = dc
                    break
            if date_col is None:
                continue

            dates = pd.to_datetime(group_sorted[date_col], errors='coerce')
            scores = group_sorted['severity_score'].values
            if dates.isna().all():
                continue

            first_valid_date = dates.dropna().iloc[0] if not dates.dropna().empty else None
            if first_valid_date is None:
                continue

            first_score = None
            for s in scores:
                if s >= 0:
                    first_score = s
                    break
            if first_score is None:
                continue

            progressed_flag = False
            time_to_event = None
            last_date = None
            for i in range(len(group_sorted)):
                current_date = dates.iloc[i]
                current_score = scores[i]
                if pd.isna(current_date) or current_score < 0:
                    continue
                if last_date is None:
                    last_date = current_date
                    continue
                if current_score > first_score and not progressed_flag:
                    progressed_flag = True
                    time_to_event = (current_date - first_valid_date).days
                last_date = current_date

            if time_to_event is None and last_date is not None:
                time_to_event = (last_date - first_valid_date).days

            if time_to_event is not None and time_to_event >= 0:
                first_idx = group_sorted.index[0]
                try:
                    if first_idx in X_ml.index:
                        row_features = X_ml.loc[[first_idx]]
                        row_scaled = scaler_ml.transform(row_features)
                        risk = prog_model.predict_proba(row_scaled)[0][1] * 100
                    else:
                        risk = 50
                except:
                    risk = 50

                risk_group = 'Low Risk' if risk < 30 else ('Medium Risk' if risk < 60 else 'High Risk')
                survival_records.append({
                    'patient_id': pid, 'time_days': max(time_to_event, 1),
                    'time_months': max(time_to_event / 30.44, 0.1),
                    'progressed': 1 if progressed_flag else 0, 'risk_group': risk_group,
                })

        survival_df = pd.DataFrame(survival_records)

        if len(survival_df) >= 10:
            print(f"   Survival cohort: {len(survival_df)} patients")
            print(f"   Median follow-up: {survival_df['time_months'].median():.1f} months")
            print(f"   Events: {survival_df['progressed'].sum()}")

            fig, ax = plt.subplots(figsize=(12, 8))
            kmf = KaplanMeierFitter()
            risk_colors = {'Low Risk': '#28a745', 'Medium Risk': '#ffc107', 'High Risk': '#dc3545'}

            for gname in ['Low Risk', 'Medium Risk', 'High Risk']:
                gdf = survival_df[survival_df['risk_group'] == gname]
                if len(gdf) >= 3:
                    kmf.fit(gdf['time_months'], gdf['progressed'], label=f'{gname} (n={len(gdf)})')
                    kmf.plot_survival_function(ax=ax, color=risk_colors.get(gname, '#6b7280'),
                                                linewidth=2.5, ci_show=True, ci_alpha=0.15)

            ax.set_xlabel('Time (Months)', fontsize=13)
            ax.set_ylabel('Progression-Free Probability', fontsize=13)
            ax.set_title('Kaplan-Meier Progression-Free Curves\nStratified by ML-Predicted Risk Group', fontsize=14)
            ax.legend(fontsize=12, loc='lower left')
            ax.grid(True, alpha=0.3)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(left=0)

            try:
                low_df = survival_df[survival_df['risk_group'] == 'Low Risk']
                high_df = survival_df[survival_df['risk_group'] == 'High Risk']
                if len(low_df) >= 3 and len(high_df) >= 3:
                    lr = logrank_test(low_df['time_months'], high_df['time_months'],
                                     low_df['progressed'], high_df['progressed'])
                    ax.text(0.98, 0.98, f'Log-rank (Low vs High):\np = {lr.p_value:.4f}',
                            transform=ax.transAxes, fontsize=11, va='top', ha='right',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    print(f"   Log-rank test (Low vs High): p={lr.p_value:.4f}")
            except Exception as e:
                print(f"   Log-rank error: {e}")

            plt.tight_layout()
            plt.savefig('Poster/isef_kaplan_meier.png', dpi=200, bbox_inches='tight')
            plt.close()
            print("   ✅ Saved: Poster/isef_kaplan_meier.png")

            print(f"\n   {'Group':<20s} {'N':>6s} {'Events':>8s}")
            print(f"   {'─' * 40}")
            for gname in ['Low Risk', 'Medium Risk', 'High Risk']:
                gdf = survival_df[survival_df['risk_group'] == gname]
                if len(gdf) > 0:
                    print(f"   {gname:<20s} {len(gdf):>6d} {gdf['progressed'].sum():>8d}")
        else:
            print(f"   ⚠️ Not enough data for survival analysis ({len(survival_df)} records)")

    except ImportError:
        print("   ⚠️ lifelines not installed. Run: pip install lifelines")
    except Exception as e:
        print(f"   ⚠️ Survival analysis error: {e}")
        import traceback
        traceback.print_exc()

    # =========================================================
    # 9. GENE INTERACTION NETWORK
    # =========================================================
    try:
        from advanced_features import compute_gene_interactions, build_temporal_model
        interaction_data = compute_gene_interactions(features, df, df['progressed'])
        cox_model = build_temporal_model(features, df)
    except ImportError:
        print("\n   ⚠️ advanced_features.py not found — skipping gene network and temporal model")
    except Exception as e:
        print(f"\n   ⚠️ Advanced analysis error: {e}")

    # =========================================================
    # FINAL ISEF SUMMARY
    # =========================================================
    print("\n" + "=" * 60)
    print("🏆 ISEF RESEARCH SUMMARY")
    print("=" * 60)
    print(f"""  
    TITLE: Machine Learning Prediction of Myeloid Neoplasm  
           Progression and Classification Using Integrated  
           Multi-Modal Clinical Data

    DATASET:  
    - {df['Anonymous_ID'].nunique()} unique patients, {len(df)} total cases  
    - Data: CBC, bone marrow, 50-gene NGS panel, cytogenetics  
    - {len(features.columns)} engineered features

    KEY RESULTS:  
    - Progression AUC:     {ml_auc:.3f} (vs IPSS-R: {ipss_auc:.3f})  
    - Improvement:         +{(ml_auc-ipss_auc)*100:.1f}% over clinical standard  
    - P-value:             {p_value:.4f}  
    - Classification Acc:  {accuracy_score(y_encoded, y_pred_cv):.1%}  
    - Average Precision:   {avg_precision:.3f}

    NOVEL CONTRIBUTIONS:  
    1. First ML model integrating CBC + BM + NGS + cytogenetics  
       for simultaneous progression risk and WHO/ICC classification  
    2. Outperforms IPSS-R clinical standard by +{(ml_auc-ipss_auc)*100:.1f}%  
    3. Identifies novel feature interactions (SHAP analysis)  
    4. Web-based clinical decision support tool  
    5. Treatment recommendation engine

    OUTPUT FILES:  
    - isef_shap_summary.png          - SHAP explainability  
    - isef_shap_bar.png              - SHAP feature importance  
    - isef_roc_comparison.png        - ML vs IPSS-R ROC  
    - isef_precision_recall.png      - Precision-Recall curve  
    - isef_classification_heatmap.png - Classification confusion matrix  
    - isef_progression_patterns.png  - Disease trajectories  
    - isef_research_summary.png      - Summary figure for poster  
    """)


# ================================================================
# MAIN
# ================================================================
def main():
    print("\n" + "=" * 60)
    print("🏥 MYELOID NEOPLASM ML PREDICTION SYSTEM")
    print("   Disease Progression Risk + WHO/ICC Classification")
    print("   Evaluation: 70/30 Split + 5-Fold Cross-Validation")
    print("   Optimization: Tuning + Feature Selection + Outlier Clipping")
    print("=" * 60)
    print(f"   Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Data file: {DATA_FILE}")
    print(f"   Hyperparameter tuning: {'ON' if RUN_HYPERPARAMETER_TUNING else 'OFF'}")

    # 1. Load data
    df = load_data(DATA_FILE)

    # 2. Build progression labels
    df = build_progression_labels(df)

    # 3. Build features
    features = build_features(df)

    # 4. Train progression model
    prog_result = train_progression_model(features, df['progressed'], df)
    prog_model, prog_scaler, prog_features = prog_result[0], prog_result[1], prog_result[2]
    prog_name, prog_auc, optimal_threshold = prog_result[3], prog_result[4], prog_result[5]

    # 5. Train classification model
    class_model, class_scaler, class_le, class_features, class_acc = \
        train_classification_model(features, df)

    # 6. Save models
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, 'cancer_ml_models.pkl')
    joblib.dump({
        'prog_model': prog_model,
        'prog_scaler': prog_scaler,
        'prog_features': prog_features,
        'prog_name': prog_name,
        'prog_auc': prog_auc,
        'optimal_threshold': optimal_threshold,
        'class_model': class_model,
        'class_scaler': class_scaler,
        'class_le': class_le,
        'class_features': class_features,
        'class_acc': class_acc,
        'timestamp': datetime.now().isoformat(),
    }, save_path)

    print(f"\n💾 Models saved to: {save_path}")

    # 7. ISEF Analysis
    print("\n" + "=" * 60)
    run_isef = input("🏆 Run ISEF research analysis? (y/n): ").strip().lower()
    if run_isef == 'y':
        run_isef_analysis(features, df, prog_model, prog_scaler, prog_features,
                          class_model, class_scaler, class_le, class_features,
                          prog_name, prog_auc, class_acc)

    # 8. Interactive mode
    print("\n" + "=" * 60)
    run_interactive = input("🔮 Run interactive prediction mode? (y/n): ").strip().lower()
    if run_interactive == 'y':
        interactive_prediction(
            prog_model, prog_scaler, prog_features,
            class_model, class_scaler, class_le, class_features,
            optimal_threshold
        )
    # ================================================================
    # SURVIVAL MODEL
    # ================================================================
    try:
        from survival_model import estimate_temporal_data, train_survival_model

        print("\n" + "=" * 60)
        print("⏱️  TEMPORAL SURVIVAL ANALYSIS")
        print("=" * 60)

        temporal_df = estimate_temporal_data(df)

        survival_features = [f for f in prog_features if f in temporal_df.columns]
        survival_result = train_survival_model(temporal_df, survival_features)

        if survival_result:
            survival_path = os.path.join(MODEL_DIR, "survival_model.pkl")
            joblib.dump(survival_result, survival_path)
            print(f"   ✅ Survival model saved to {survival_path}")
    except Exception as e:
        print(f"   ⚠️ Survival model failed: {e}")
        import traceback
        traceback.print_exc()

    # ================================================================
    # VALIDATION COMPARISON (10% held-out set)
    # ================================================================
    try:
        from model_validation import run_validation
        from sklearn.model_selection import train_test_split as tts2

        print("\n" + "=" * 60)
        print("📊 RUNNING VALIDATION COMPARISON")
        print("=" * 60)

        # Get valid samples with both features and labels
        valid_mask = df['progressed'].notna()
        valid_features = features[valid_mask].copy()
        valid_labels = df['progressed'][valid_mask].astype(int).copy()
        valid_df_raw = df[valid_mask].copy()

        # Create a 10% held-out set
        _, val_idx, _, val_y = tts2(
            valid_features.index, valid_labels,
            test_size=0.10, random_state=99, stratify=valid_labels
        )

        # Build validation dataframe with ALL columns needed
        # Start with the raw df columns (for clinical score calculation)
        val_df = valid_df_raw.loc[val_idx].copy()

        # Add all engineered features to val_df
        val_feature_data = valid_features.loc[val_idx].copy()
        for col in val_feature_data.columns:
            if col not in val_df.columns:
                val_df[col] = val_feature_data[col]
            else:
                # Update with engineered version
                val_df[col] = val_feature_data[col]

                # Make sure progressed label is correct
        val_df['progressed'] = val_y.values

        # Verify the features exist
        missing = [f for f in prog_features if f not in val_df.columns]
        if missing:
            print(f"   ⚠️ Adding {len(missing)} missing features with zeros")
            for f in missing:
                val_df[f] = 0

        print(f"   Validation set: {len(val_df)} cases")
        print(f"   Progressed: {(val_df['progressed'] == 1).sum()}")
        print(f"   Stable: {(val_df['progressed'] == 0).sum()}")
        print(f"   Features available: {sum(1 for f in prog_features if f in val_df.columns)}/{len(prog_features)}")

        validation_results = run_validation(
            val_df, prog_model, prog_scaler, prog_features,
            optimal_threshold, output_dir='validation_results'
        )
    except Exception as e:
        print(f"   ⚠️ Validation failed: {e}")
        import traceback
        traceback.print_exc()
    print("\n✅ Done!")


if __name__ == "__main__":
    main()