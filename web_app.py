"""
Myeloid Neoplasm ML Prediction — Web Interface
===============================================
Run: python web_app.py
Open: http://localhost:5000

Features:
- Manual patient data entry
- CSV batch upload
- Treatment recommendations
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from datetime import datetime
from io import StringIO
from io import BytesIO
import csv
from ipssm_calculator import calculate_ipssr, calculate_ipssm, compare_scoring_systems
from clinical_scores import calculate_chrs, calculate_ccus_score, calculate_eln2022, get_disease_specific_scores
from survival_model import predict_survival
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload

# ================================================================
# NUMPY JSON ENCODER
# ================================================================
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)


def clean_value(val):
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (np.ndarray,)):
        return val.tolist()
    return val


# ================================================================
# LOAD SAVED MODELS
# ================================================================
MODEL_PATH = os.path.join("saved_models", "cancer_ml_models.pkl")

print("📂 Loading saved models...")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}\n"  
        f"Run cancer_model_ml.py first to train and save models."
    )

models = joblib.load(MODEL_PATH)

prog_model = models['prog_model']
prog_scaler = models['prog_scaler']
prog_features = models['prog_features']
prog_name = models['prog_name']
prog_auc = float(models['prog_auc'])
optimal_threshold = float(models.get('optimal_threshold', 0.5))

class_model = models['class_model']
class_scaler = models['class_scaler']
class_le = models['class_le']
class_features = models['class_features']
class_acc = float(models['class_acc'])

print(f"✅ Models loaded successfully!")
print(f"   Progression: {prog_name} (AUC: {prog_auc:.3f})")
print(f"   Classification: Random Forest (Acc: {class_acc:.3f})")
print(f"   Threshold: {optimal_threshold:.2f}")
# Load survival model
SURVIVAL_PATH = os.path.join("saved_models", "survival_model.pkl")
survival_data = None
if os.path.exists(SURVIVAL_PATH):
    survival_data = joblib.load(SURVIVAL_PATH)
    print(f"✅ Survival model loaded")
else:
    print(f"⚠️  No survival model found — will use parametric estimation")
prog_auc_val = models.get('prog_auc', 0)
# ================================================================
# TREATMENT RECOMMENDATION ENGINE
# ================================================================
TREATMENT_DATABASE = {
    'CHIP': {
        'risk_low': {
            'primary': 'Observation / Watchful Waiting',
            'details': [
                'No treatment required at this time',
                'Annual CBC monitoring recommended',
                'Repeat bone marrow biopsy only if clinical changes occur',
                'Cardiovascular risk assessment (CHIP associated with increased CV risk)',
                'Consider referral to cardiology for CV risk management',
            ],
            'medications': [],
            'monitoring': 'CBC every 6-12 months',
            'clinical_trials': 'Consider enrollment in CHIP cardiovascular outcome studies',
            'prognosis': 'Excellent — annual risk of transformation to MDS/AML is approximately 0.5-1%',
        },
        'risk_medium': {
            'primary': 'Enhanced Surveillance',
            'details': [
                'CBC every 3-6 months',
                'Consider repeat bone marrow biopsy in 6-12 months',
                'Monitor for development of cytopenias (would upgrade to CCUS)',
                'Cardiovascular risk factor management',
                'Genetic counseling if germline predisposition suspected (e.g., DDX41)',
            ],
            'medications': [],
            'monitoring': 'CBC every 3-6 months, consider BM biopsy in 6-12 months',
            'clinical_trials': 'Consider CHIP intervention trials',
            'prognosis': 'Good — monitor for progression to CCUS/MDS',
        },
        'risk_high': {
            'primary': 'Close Surveillance + Risk Factor Management',
            'details': [
                'CBC every 2-3 months',
                'Repeat bone marrow biopsy in 3-6 months',
                'Aggressive cardiovascular risk management',
                'Consider referral to MDS specialist',
                'Evaluate for germline predisposition syndromes',
            ],
            'medications': [],
            'monitoring': 'CBC every 2-3 months with BM biopsy in 3-6 months',
            'clinical_trials': 'Strongly consider CHIP/CCUS intervention trials',
            'prognosis': 'Monitor closely — higher risk of progression',
        }
    },
    'CCUS': {
        'risk_low': {
            'primary': 'Active Surveillance',
            'details': [
                'CBC every 3-6 months',
                'Repeat bone marrow biopsy in 6-12 months',
                'Monitor for worsening cytopenias or development of dysplasia',
                'Supportive care for cytopenias as needed',
            ],
            'medications': [
                'Erythropoiesis-stimulating agents (ESAs) if symptomatic anemia',
            ],
            'monitoring': 'CBC every 3-6 months, BM biopsy in 6-12 months',
            'clinical_trials': 'Consider CCUS early intervention trials',
            'prognosis': 'Generally favorable — risk of MDS transformation ~10-15% over 5 years',
        },
        'risk_medium': {
            'primary': 'Enhanced Surveillance + Supportive Care',
            'details': [
                'CBC every 2-3 months',
                'Repeat bone marrow biopsy in 6 months',
                'Supportive transfusions if symptomatic',
                'Consider hematology referral to MDS center of excellence',
            ],
            'medications': [
                'ESAs for anemia (Epoetin alfa or Darbepoetin)',
                'G-CSF if recurrent infections with neutropenia',
            ],
            'monitoring': 'CBC every 2-3 months, BM biopsy in 6 months',
            'clinical_trials': 'Consider early MDS intervention trials',
            'prognosis': 'Moderate — closer monitoring warranted',
        },
        'risk_high': {
            'primary': 'Close Monitoring + Consider Early Intervention',
            'details': [
                'CBC every 1-2 months',
                'Repeat bone marrow biopsy in 3-6 months',
                'Referral to transplant center if eligible',
                'Consider clinical trial enrollment',
            ],
            'medications': [
                'ESAs for anemia',
                'G-CSF for neutropenia',
                'Supportive transfusions',
            ],
            'monitoring': 'CBC every 1-2 months, BM biopsy in 3-6 months',
            'clinical_trials': 'Strongly recommended — early intervention trials',
            'prognosis': 'Higher risk of progression — consider proactive approach',
        }
    },
    'MDS-Low Grade': {
        'risk_low': {
            'primary': 'Supportive Care + Observation',
            'details': [
                'Watch and wait if asymptomatic with mild cytopenias',
                'Supportive transfusions as needed',
                'Erythropoiesis-stimulating agents for anemia (EPO level <500)',
                'Iron chelation if transfusion-dependent (>20 units)',
                'Consider Luspatercept (Reblozyl) for RS-positive MDS with anemia',
            ],
            'medications': [
                'Epoetin alfa 40,000-60,000 units SC weekly OR',
                'Darbepoetin alfa 150-300 mcg SC every 2-3 weeks',
                'Luspatercept 1.0-1.75 mg/kg SC every 3 weeks (if ring sideroblasts)',
                'Deferasirox (Exjade/Jadenu) for iron overload from transfusions',
            ],
            'monitoring': 'CBC every 2-3 months, BM biopsy every 6-12 months',
            'clinical_trials': 'Consider trials for lower-risk MDS (e.g., Imetelstat)',
            'prognosis': 'Good — median survival 3-8 years depending on IPSS-R score',
        },
        'risk_medium': {
            'primary': 'Active Treatment Consideration',
            'details': [
                'ESAs if EPO level <500 and transfusion burden <2 units/month',
                'Consider Lenalidomide if del(5q) present',
                'Consider hypomethylating agents (HMA) if ESA failure',
                'Transplant evaluation if age-eligible (<75 typically)',
                'Iron chelation therapy if transfusion dependent',
            ],
            'medications': [
                'Lenalidomide 10mg daily x21 days/28 day cycle (if del(5q))',
                'Azacitidine 75mg/m² SC x7 days/28 day cycle (if ESA failure)',
                'Decitabine 20mg/m² IV x5 days/28 day cycle (alternative HMA)',
                'ESAs as above',
                'Iron chelation as needed',
            ],
            'monitoring': 'CBC every 1-2 months, BM biopsy every 3-6 months',
            'clinical_trials': 'Consider trials: Imetelstat, oral HMAs, novel agents',
            'prognosis': 'Moderate — treatment can significantly improve quality of life',
        },
        'risk_high': {
            'primary': 'Hypomethylating Agent Therapy + Transplant Evaluation',
            'details': [
                'Start HMA therapy (Azacitidine or Decitabine)',
                'Urgent transplant evaluation if eligible',
                'Close monitoring for transformation to higher-risk MDS or AML',
                'Aggressive supportive care',
            ],
            'medications': [
                'Azacitidine 75mg/m² SC x7 days/28 day cycle',
                'Decitabine 20mg/m² IV x5 days/28 day cycle',
                'Oral Decitabine/Cedazuridine (Inqovi) 35mg/100mg daily x5 days/28 day cycle',
                'Supportive transfusions and growth factors',
            ],
            'monitoring': 'CBC weekly during treatment, BM biopsy every 2-4 cycles',
            'clinical_trials': 'Strongly consider — novel agents, combination therapies',
            'prognosis': 'Close monitoring needed — risk of progression to higher-risk disease',
        }
    },
    'MDS-High Grade': {
        'risk_low': {
            'primary': 'Hypomethylating Agent (HMA) Therapy',
            'details': [
                'Initiate HMA therapy: Azacitidine or Decitabine',
                'Minimum 4-6 cycles before assessing response',
                'Transplant evaluation for eligible patients',
                'Consider Venetoclax + Azacitidine combination',
                'Supportive care with transfusions and growth factors',
            ],
            'medications': [
                'Azacitidine 75mg/m² SC x7 days/28 day cycle',
                'OR Decitabine 20mg/m² IV x5 days/28 day cycle',
                'OR Oral Decitabine/Cedazuridine (Inqovi)',
                'Consider adding Venetoclax 400mg daily (with dose adjustments)',
                'G-CSF for febrile neutropenia prophylaxis',
                'Transfusion support as needed',
            ],
            'monitoring': 'CBC weekly during treatment, BM biopsy after 4-6 cycles',
            'clinical_trials': 'Consider combination HMA trials, IDH1/2 inhibitors if applicable',
            'prognosis': 'Median survival 1.5-3 years with HMA therapy; transplant can be curative',
        },
        'risk_medium': {
            'primary': 'HMA + Venetoclax / Transplant Evaluation',
            'details': [
                'HMA-based therapy (Azacitidine + Venetoclax preferred)',
                'Expedited transplant evaluation',
                'Consider intensive chemotherapy if fit and transplant candidate',
                'Aggressive infection prophylaxis',
                'Close blast monitoring',
            ],
            'medications': [
                'Azacitidine 75mg/m² x7 days + Venetoclax 400mg daily',
                'OR Decitabine x5 days + Venetoclax',
                'Antimicrobial prophylaxis (Levofloxacin, Posaconazole, Acyclovir)',
                'G-CSF support',
                'Transfusion support',
            ],
            'monitoring': 'CBC 2x/week during treatment, BM biopsy every 2-3 cycles',
            'clinical_trials': 'IDH1/2 inhibitors, TP53-targeted therapies, novel combinations',
            'prognosis': 'Median survival 1-2 years; allogeneic transplant offers best long-term outcome',
        },
        'risk_high': {
            'primary': 'Urgent HMA + Venetoclax / Bridge to Transplant',
            'details': [
                'Urgent initiation of HMA + Venetoclax',
                'Expedited allogeneic stem cell transplant evaluation',
                'Consider intensive AML-type induction if blast count >10% and fit',
                'Aggressive supportive care and infection management',
                'Consider clinical trial enrollment',
            ],
            'medications': [
                'Azacitidine + Venetoclax (preferred)',
                'OR Intensive chemotherapy (7+3) if transplant candidate',
                'CPX-351 (Vyxeos) if MDS-related changes',
                'Antimicrobial prophylaxis',
                'Transfusion support',
                'TLS prophylaxis with Venetoclax',
            ],
            'monitoring': 'CBC daily during induction, BM biopsy day 14 and post-recovery',
            'clinical_trials': 'Strongly recommended — novel agents, immunotherapy, targeted therapy',
            'prognosis': 'Aggressive disease — transplant offers best chance of long-term survival',
        }
    },
    'AML': {
        'risk_low': {
            'primary': 'Intensive Chemotherapy OR HMA + Venetoclax',
            'details': [
                'Fitness assessment: intensive vs. non-intensive approach',
                'FIT patients: Intensive induction chemotherapy (7+3)',
                'UNFIT patients: Azacitidine + Venetoclax',
                'Targeted therapy based on mutations (FLT3, IDH1/2, NPM1)',
                'Transplant evaluation for intermediate/adverse risk',
            ],
            'medications': [
                'FIT: Cytarabine 100-200mg/m² CI x7d + Daunorubicin 60mg/m² x3d (7+3)',
                'FIT + FLT3: Add Midostaurin 50mg BID days 8-21',
                'UNFIT: Azacitidine 75mg/m² x7d + Venetoclax 400mg daily',
                'IDH1 mutated: Ivosidenib (Tibsovo) 500mg daily',
                'IDH2 mutated: Enasidenib (Idhifa) 100mg daily',
                'CPX-351 for AML-MR (daunorubicin/cytarabine liposomal)',
            ],
            'monitoring': 'CBC daily, BM biopsy day 14 and count recovery, MRD assessment',
            'clinical_trials': 'Based on molecular profile — numerous options available',
            'prognosis': 'Varies by risk: favorable (60-70% 5yr OS), intermediate (40-50%), adverse (10-20%)',
        },
        'risk_medium': {
            'primary': 'Risk-Adapted Intensive Therapy + Transplant',
            'details': [
                'Intensive induction with molecular-targeted additions',
                'Consolidation: High-dose cytarabine (HiDAC) or transplant',
                'Transplant recommended for intermediate/adverse risk',
                'MRD monitoring to guide post-remission therapy',
                'Maintenance therapy consideration (oral azacitidine if eligible)',
            ],
            'medications': [
                '7+3 induction ± Midostaurin (FLT3+) or Gemtuzumab (CD33+)',
                'Consolidation: HiDAC 3g/m² q12h days 1,3,5 x 3-4 cycles',
                'OR Allogeneic transplant',
                'Maintenance: Oral Azacitidine (CC-486) 300mg daily x14/28 days',
                'FLT3+ maintenance: Gilteritinib after transplant',
            ],
            'monitoring': 'CBC daily during induction, MRD by flow/PCR, BM biopsies per protocol',
            'clinical_trials': 'MRD-guided therapy trials, maintenance therapy trials',
            'prognosis': 'With transplant: 40-60% long-term survival for intermediate risk',
        },
        'risk_high': {
            'primary': 'Urgent Intensive/Non-Intensive Therapy + Expedited Transplant',
            'details': [
                'Immediate treatment initiation — do not delay',
                'FIT: Intensive induction ± targeted agents',
                'UNFIT: HMA + Venetoclax ± targeted agents',
                'Expedited transplant donor search',
                'Consider clinical trial as first-line if available',
                'TP53 mutated: Consider Magrolimab trials or Eprenetapopt + Azacitidine',
            ],
            'medications': [
                'FIT: CPX-351 (if AML-MR) or standard 7+3 + targeted agent',
                'UNFIT: Azacitidine + Venetoclax ± targeted agent',
                'TP53: Decitabine 10-day or clinical trial (Magrolimab)',
                'FLT3-ITD: Midostaurin (induction) → Gilteritinib (salvage/maintenance)',
                'Aggressive antimicrobial prophylaxis',
                'Tumor lysis syndrome prophylaxis',
            ],
            'monitoring': 'Daily CBC, chemistry; BM biopsy day 14; MRD at remission',
            'clinical_trials': 'Strongly recommended — especially for TP53, complex karyotype',
            'prognosis': 'Challenging — transplant in CR1 offers best long-term outcome',
        }
    },
    'CMML': {
        'risk_low': {
            'primary': 'Observation OR HMA Therapy',
            'details': [
                'Observation if asymptomatic with stable counts',
                'HMA therapy if symptomatic or progressive cytopenias',
                'Hydroxyurea for proliferative variant (WBC >13K)',
                'Monitor for transformation to AML',
            ],
            'medications': [
                'Observation if asymptomatic',
                'Azacitidine 75mg/m² x7d/28d cycle (if symptomatic)',
                'Hydroxyurea 500-2000mg daily (proliferative variant)',
                'ESAs for anemia if EPO <500',
            ],
            'monitoring': 'CBC every 1-3 months, BM biopsy every 6-12 months',
            'clinical_trials': 'Consider CMML-specific trials',
            'prognosis': 'Median survival 2-4 years for CMML; varies by CPSS score',
        },
        'risk_medium': {
            'primary': 'HMA Therapy + Transplant Evaluation',
            'details': [
                'Initiate HMA therapy',
                'Transplant evaluation if eligible',
                'Monitor spleen size and WBC trend',
                'Consider Ruxolitinib if significant splenomegaly',
            ],
            'medications': [
                'Azacitidine 75mg/m² x7d/28d cycle',
                'OR Decitabine 20mg/m² x5d/28d cycle',
                'Hydroxyurea as needed for WBC control',
                'Ruxolitinib if splenomegaly/constitutional symptoms',
            ],
            'monitoring': 'CBC every 2-4 weeks during treatment, BM biopsy every 3-4 cycles',
            'clinical_trials': 'Consider combination HMA trials',
            'prognosis': 'HMA can improve counts and delay progression; transplant can be curative',
        },
        'risk_high': {
            'primary': 'HMA + Venetoclax / Urgent Transplant',
            'details': [
                'HMA + Venetoclax for blast increase',
                'Urgent transplant referral',
                'Consider intensive chemotherapy if rapidly progressing',
                'Close monitoring for AML transformation',
            ],
            'medications': [
                'Azacitidine + Venetoclax',
                'OR intensive chemotherapy as bridge to transplant',
                'Hydroxyurea for urgent WBC control',
                'Aggressive supportive care',
            ],
            'monitoring': 'CBC 2x/week, BM biopsy every 2-3 cycles',
            'clinical_trials': 'Strongly recommended — novel CMML-targeted therapies',
            'prognosis': 'Higher risk — transplant offers best long-term outcome',
        }
    },
    'MDS/MPN': {
        'risk_low': {
            'primary': 'Observation OR HMA Therapy',
            'details': [
                'Similar approach to CMML management',
                'HMA therapy if symptomatic cytopenias or increasing blasts',
                'Hydroxyurea for proliferative features',
                'Evaluate for specific MDS/MPN subtypes (MDS/MPN-RS-T, aCML)',
            ],
            'medications': [
                'Azacitidine or Decitabine (if symptomatic)',
                'Hydroxyurea for leukocytosis',
                'ESAs for anemia',
                'Ruxolitinib if JAK2+ with splenomegaly',
            ],
            'monitoring': 'CBC every 1-3 months, BM biopsy every 6-12 months',
            'clinical_trials': 'Consider MDS/MPN overlap trials',
            'prognosis': 'Variable — depends on specific subtype and blast count',
        },
        'risk_medium': {
            'primary': 'HMA Therapy + Transplant Evaluation',
            'details': [
                'Initiate HMA-based therapy',
                'Transplant evaluation if eligible',
                'Consider combination therapy (HMA + Venetoclax)',
                'Monitor for AML transformation',
            ],
            'medications': [
                'Azacitidine 75mg/m² x7d/28d cycle ± Venetoclax',
                'Decitabine as alternative HMA',
                'Hydroxyurea as needed',
                'Supportive care',
            ],
            'monitoring': 'CBC every 2-4 weeks, BM biopsy every 3-4 cycles',
            'clinical_trials': 'Consider novel MDS/MPN combination trials',
            'prognosis': 'Moderate — transplant should be considered if eligible',
        },
        'risk_high': {
            'primary': 'Urgent HMA + Venetoclax / Bridge to Transplant',
            'details': [
                'Urgent initiation of combination therapy',
                'Expedited transplant evaluation',
                'Consider AML-type induction if rapidly progressing',
                'Aggressive supportive care',
            ],
            'medications': [
                'Azacitidine + Venetoclax (preferred)',
                'OR intensive chemotherapy if fit',
                'Aggressive antimicrobial prophylaxis',
                'Transfusion support',
            ],
            'monitoring': 'CBC 2-3x/week, BM biopsy every 2-3 cycles',
            'clinical_trials': 'Strongly recommended',
            'prognosis': 'Challenging — transplant offers best chance of long-term control',
        }
    },
    'MPN': {
        'risk_low': {
            'primary': 'Risk-Adapted Therapy Based on MPN Subtype',
            'details': [
                'PV: Phlebotomy ± low-dose aspirin; target Hct <45%',
                'ET: Low-dose aspirin; cytoreduction if high-risk',
                'PMF: Observation if asymptomatic; Ruxolitinib if symptomatic',
                'Cardiovascular risk management',
            ],
            'medications': [
                'PV: Phlebotomy + Aspirin 81mg daily',
                'ET: Aspirin 81mg daily ± Hydroxyurea or Anagrelide',
                'PMF: Ruxolitinib 5-20mg BID if symptomatic splenomegaly',
                'Interferon alfa (Pegylated) for younger PV/ET patients',
            ],
            'monitoring': 'CBC every 1-3 months, JAK2 VAF if applicable',
            'clinical_trials': 'Consider interferon trials, novel JAK inhibitors',
            'prognosis': 'Generally good — PV/ET median survival >15 years; PMF more variable',
        },
        'risk_medium': {
            'primary': 'Cytoreductive Therapy',
            'details': [
                'Hydroxyurea for PV/ET with high-risk features',
                'Ruxolitinib for PMF with intermediate/high risk',
                'Consider Interferon for younger patients',
                'Monitor for fibrotic or blast transformation',
            ],
            'medications': [
                'Hydroxyurea 500-2000mg daily',
                'Ruxolitinib 5-20mg BID (PMF, post-PV/ET MF)',
                'Pegylated Interferon alfa-2a',
                'Aspirin 81mg daily',
            ],
            'monitoring': 'CBC every 1-2 months, BM biopsy annually',
            'clinical_trials': 'Novel JAK inhibitors, BET inhibitors, combination trials',
            'prognosis': 'Good with treatment; monitor for disease transformation',
        },
        'risk_high': {
            'primary': 'Aggressive Treatment + Transplant Consideration',
            'details': [
                'Ruxolitinib or other JAK inhibitor',
                'Transplant evaluation for high-risk PMF',
                'Monitor for blast transformation',
                'Consider clinical trials with novel agents',
            ],
            'medications': [
                'Ruxolitinib 15-20mg BID',
                'Fedratinib 400mg daily (Ruxolitinib failure)',
                'Pacritinib (for severe thrombocytopenia)',
                'Momelotinib (for anemia-predominant MF)',
            ],
            'monitoring': 'CBC every 2-4 weeks, BM biopsy every 3-6 months',
            'clinical_trials': 'Strongly recommended — combination JAK inhibitor trials',
            'prognosis': 'Variable — transplant can be curative for eligible patients',
        }
    },
    'Not Classifiable': {
        'risk_low': {
            'primary': 'Observation + Monitoring',
            'details': [
                'Monitor CBC for development of cytopenias or other abnormalities',
                'Repeat bone marrow biopsy if clinical changes occur',
                'Review for possible non-neoplastic causes of abnormalities',
                'Reassess classification with future data',
            ],
            'medications': [],
            'monitoring': 'CBC every 6-12 months',
            'clinical_trials': 'Not typically indicated at this time',
            'prognosis': 'Generally favorable — may represent very early/indolent disease or non-neoplastic condition',
        },
        'risk_medium': {
            'primary': 'Enhanced Surveillance',
            'details': [
                'Closer monitoring with CBC every 3-6 months',
                'Consider repeat bone marrow biopsy in 6 months',
                'Additional molecular testing if not done',
                'Referral to MDS specialist for classification review',
            ],
            'medications': [
                'Supportive care as needed for any cytopenias',
            ],
            'monitoring': 'CBC every 3-6 months, consider repeat BM biopsy',
            'clinical_trials': 'Consider if features suggestive of evolving myeloid neoplasm',
            'prognosis': 'Requires close follow-up to define disease trajectory',
        },
        'risk_high': {
            'primary': 'Urgent Re-evaluation + Specialist Referral',
            'details': [
                'Urgent repeat bone marrow biopsy with comprehensive workup',
                'Expanded molecular panel if not done',
                'Referral to academic MDS/AML center',
                'Consider treatment based on clinical presentation',
            ],
            'medications': [
                'Based on clinical presentation — may require HMA or supportive care',
            ],
            'monitoring': 'CBC every 1-2 months, urgent BM biopsy',
            'clinical_trials': 'Consider based on emerging classification',
            'prognosis': 'Needs clarification — high risk features warrant aggressive workup',
        }
    },
    'Other': {
        'risk_low': {
            'primary': 'Subtype-Specific Management',
            'details': [
                'Management depends on specific diagnosis',
                'May include observation, targeted therapy, or standard chemotherapy',
                'Referral to specialist with expertise in the specific subtype',
            ],
            'medications': ['Subtype-dependent'],
            'monitoring': 'Subtype-dependent — typically CBC every 1-3 months',
            'clinical_trials': 'Based on specific diagnosis',
            'prognosis': 'Variable — depends on specific subtype',
        },
        'risk_medium': {
            'primary': 'Active Treatment Consideration',
            'details': [
                'Treatment based on specific subtype and risk factors',
                'Consider HMA-based therapy if myeloid neoplasm',
                'Transplant evaluation if appropriate',
            ],
            'medications': ['Based on specific diagnosis'],
            'monitoring': 'CBC every 2-4 weeks during treatment',
            'clinical_trials': 'Consider based on specific diagnosis',
            'prognosis': 'Variable',
        },
        'risk_high': {
            'primary': 'Urgent Specialist Evaluation + Treatment',
            'details': [
                'Urgent referral to specialist',
                'Treatment initiation based on clinical urgency',
                'Consider clinical trial enrollment',
            ],
            'medications': ['Based on specific diagnosis and clinical urgency'],
            'monitoring': 'Close monitoring — frequency based on treatment',
            'clinical_trials': 'Strongly recommended',
            'prognosis': 'Requires aggressive approach',
        }
    }
}


def get_mutation_specific_recommendations(patient_data, predicted_class):
    """Generate mutation-specific treatment recommendations"""
    recommendations = []

    if patient_data.get('TP53_mutated', 0) == 1:
        recommendations.append({
            'gene': 'TP53',
            'significance': 'Adverse prognosis marker',
            'implications': [
                'Associated with poor response to conventional chemotherapy',
                'Consider Eprenetapopt (APR-246) + Azacitidine trials',
                'Magrolimab + Azacitidine trials may be available',
                'Allogeneic transplant should be considered early',
                'Venetoclax-based combinations may have activity',
                'Decitabine 10-day regimen may have improved response in TP53-mutant MDS/AML',
            ]
        })

    if patient_data.get('FLT3_mutated', 0) == 1:
        recommendations.append({
            'gene': 'FLT3',
            'significance': 'Targetable with FLT3 inhibitors',
            'implications': [
                'Midostaurin: Add to induction chemotherapy (RATIFY trial)',
                'Gilteritinib: Approved for relapsed/refractory FLT3+ AML',
                'Quizartinib: Approved for FLT3-ITD+ newly diagnosed AML',
                'Consider FLT3 inhibitor maintenance post-transplant',
            ]
        })

    if patient_data.get('IDH1_mutated', 0) == 1:
        recommendations.append({
            'gene': 'IDH1',
            'significance': 'Targetable with IDH1 inhibitor',
            'implications': [
                'Ivosidenib (Tibsovo): Approved for newly diagnosed and R/R AML',
                'Ivosidenib + Azacitidine: Approved for newly diagnosed AML (unfit)',
                'Olutasidenib: Alternative IDH1 inhibitor for R/R AML',
                'Can achieve durable responses including in older patients',
            ]
        })

    if patient_data.get('IDH2_mutated', 0) == 1:
        recommendations.append({
            'gene': 'IDH2',
            'significance': 'Targetable with IDH2 inhibitor',
            'implications': [
                'Enasidenib (Idhifa): Approved for relapsed/refractory IDH2+ AML',
                'Consider combination with HMA for first-line',
                'Monitor for differentiation syndrome',
            ]
        })

    if patient_data.get('NPM1_mutated', 0) == 1:
        recommendations.append({
            'gene': 'NPM1',
            'significance': 'Favorable prognosis (if no FLT3-ITD)',
            'implications': [
                'Good response to intensive chemotherapy',
                'Measurable residual disease (MRD) monitoring by RT-qPCR',
                'If FLT3 negative: may not need transplant in CR1',
                'Menin inhibitors (Revumenib, Ziftomenib) in clinical trials',
                'Consider oral Azacitidine maintenance after chemotherapy',
            ]
        })

    if patient_data.get('SF3B1_mutated', 0) == 1:
        recommendations.append({
            'gene': 'SF3B1',
            'significance': 'Generally favorable in MDS',
            'implications': [
                'Luspatercept (Reblozyl): Particularly effective in SF3B1+ MDS with ring sideroblasts',
                'Good prognosis in MDS, especially MDS-RS',
                'May respond well to ESAs',
                'Lower risk of AML transformation compared to other MDS subtypes',
            ]
        })

    if patient_data.get('JAK2_mutated', 0) == 1:
        recommendations.append({
            'gene': 'JAK2',
            'significance': 'Diagnostic for MPN; targetable',
            'implications': [
                'Ruxolitinib (Jakafi): JAK1/2 inhibitor for MF, PV',
                'Fedratinib: JAK2 inhibitor for MF (after Ruxolitinib)',
                'Phlebotomy for PV to maintain Hct <45%',
                'Aspirin 81mg daily for thrombosis prevention',
                'Monitor JAK2 V617F VAF as response marker',
            ]
        })

    if patient_data.get('ASXL1_mutated', 0) == 1:
        recommendations.append({
            'gene': 'ASXL1',
            'significance': 'Adverse prognosis in MDS and CMML',
            'implications': [
                'Associated with worse outcomes in MDS and MDS/MPN',
                'Consider earlier transplant evaluation',
                'EZH2 inhibitors in clinical trials may be relevant',
                'Monitor for clonal evolution',
            ]
        })

    if patient_data.get('RUNX1_mutated', 0) == 1:
        recommendations.append({
            'gene': 'RUNX1',
            'significance': 'Adverse prognosis in AML (WHO entity: AML with mutated RUNX1)',
            'implications': [
                'Consider more aggressive therapy',
                'Transplant recommended in CR1',
                'Monitor for clonal evolution',
            ]
        })

    if patient_data.get('DDX41_mutated', 0) == 1:
        recommendations.append({
            'gene': 'DDX41',
            'significance': 'Germline predisposition gene',
            'implications': [
                'Consider germline testing to confirm hereditary predisposition',
                'Generally favorable response to intensive chemotherapy',
                'Good outcomes with allogeneic transplant',
                'Family screening recommended if germline confirmed',
                'Genetic counseling referral',
            ]
        })

    if patient_data.get('SRSF2_mutated', 0) == 1:
        recommendations.append({
            'gene': 'SRSF2',
            'significance': 'Common in CMML; adverse in MDS',
            'implications': [
                'Strongly associated with CMML',
                'May respond to HMA therapy',
                'Spliceosome-targeted therapies in clinical trials (H3B-8800)',
            ]
        })

    if patient_data.get('EZH2_mutated', 0) == 1:
        recommendations.append({
            'gene': 'EZH2',
            'significance': 'Adverse prognosis',
            'implications': [
                'Loss-of-function mutations common in MDS/MPN',
                'EZH2 inhibitors may paradoxically not be effective (loss-of-function)',
                'Consider transplant evaluation',
            ]
        })

    return recommendations


def get_treatment_recommendation(predicted_class, risk_category, risk_score, patient_data):
    """Get comprehensive treatment recommendation"""

    risk_key = f"risk_{risk_category.lower()}"

    # Map classification to treatment database key
    class_mapping = {
        'CHIP': 'CHIP',
        'CCUS': 'CCUS',
        'MDS-Low Grade': 'MDS-Low Grade',
        'MDS-High Grade': 'MDS-High Grade',
        'AML': 'AML',
        'CMML': 'CMML',
        'MDS/MPN': 'MDS/MPN',
        'MPN': 'MPN',
        'Not Classifiable': 'Not Classifiable',
        'Other': 'Other',
    }

    db_key = class_mapping.get(predicted_class, 'Other')
    treatment_data = TREATMENT_DATABASE.get(db_key, TREATMENT_DATABASE['Other'])
    recommendation = treatment_data.get(risk_key, treatment_data['risk_low'])

    # Get mutation-specific recommendations
    mutation_recs = get_mutation_specific_recommendations(patient_data, predicted_class)

    # Cytogenetic-specific notes
    cyto_notes = []
    if patient_data.get('cyto_complex', 0) == 1:
        cyto_notes.append({
            'finding': 'Complex Karyotype (≥3 abnormalities)',
            'implications': [
                'Adverse risk category in all prognostic scoring systems',
                'Poor response to conventional chemotherapy',
                'Consider transplant early if eligible',
                'TP53 mutation should be assessed (frequently co-occurs)',
            ]
        })
    if patient_data.get('cyto_del5q', 0) == 1:
        cyto_notes.append({
            'finding': 'del(5q)',
            'implications': [
                'Lenalidomide 10mg daily is treatment of choice in lower-risk MDS',
                'Good prognosis if isolated del(5q) without TP53 mutation',
                'Monitor for TP53 clone expansion during Lenalidomide therapy',
            ]
        })
    if patient_data.get('cyto_del7', 0) == 1:
        cyto_notes.append({
            'finding': 'del(7) / Monosomy 7',
            'implications': [
                'Adverse prognosis',
                'Consider HMA-based therapy',
                'Transplant evaluation recommended',
                'Poor response to Lenalidomide',
            ]
        })

    return {
        'primary_treatment': recommendation['primary'],
        'details': recommendation['details'],
        'medications': recommendation['medications'],
        'monitoring': recommendation['monitoring'],
        'clinical_trials': recommendation['clinical_trials'],
        'prognosis': recommendation['prognosis'],
        'mutation_specific': mutation_recs,
        'cytogenetic_notes': cyto_notes,
        'disclaimer': (
            'These recommendations are generated by an AI model for research/educational '  
            'purposes only. They are NOT a substitute for clinical judgment. All treatment '  
            'decisions should be made by qualified hematologists/oncologists in consultation '  
            'with the patient, considering individual patient factors, comorbidities, '  
            'preferences, and institutional protocols. Always refer to current NCCN guidelines '  
            'and institutional protocols.'
        )
    }


# ================================================================
# SEVERITY MAPPING (for CSV upload)
# ================================================================
SEVERITY_MAP = {
    'not classifiable as myeloid neoplasm': 0,
    'chip': 1, 'ccus': 2,
    'mds, nos': 3, 'mds-nos': 3, 'mds-sld': 3, 'mds-mld': 3,
    'mds-rs': 3, 'mds-rs-sld': 3, 'mds-rs-mld': 3,
    'mds with low blasts': 3, 'mds with low blasts (mds-lb)': 3,
    'mds-lb': 3, 'mds-sf3b1': 3, 'mds, unclassifiable': 3,
    'mds del(5q)': 4, 'mds with del(5q)': 4,
    'mds with biallelic tp53 inactivation': 7,
    'mds with increased blasts': 5,
    'mds with increased blasts (mds-ib)': 5,
    'mds with increased blasts (mds-ib1)': 5,
    'mds-ib': 5, 'mds-ib1': 5, 'mds-eb1': 5,
    'mds with increased blasts (mds-ib2)': 6,
    'mds-ib2': 6, 'mds-eb2': 6,
    'mds with excess blasts': 5, 'mds with excess blasts (mds-eb)': 5,
    'cmml': 4, 'cmml, nos': 4, 'cmml-0': 4,
    'cmml-1': 5, 'cmml-2': 6,
    'mpn, nos': 3, 'mpn': 3, 'polycythemia vera': 3,
    'essential thrombocythemia': 3, 'et': 3, 'pv': 3,
    'primary myelofibrosis': 4, 'pmf': 4, 'myelofibrosis': 4,
    'mds/mpn': 5, 'mds/mpn, nos': 5,
    'aml': 8, 'aml, nos': 8,
    'aml with myelodysplasia-related changes': 9,
    'aml, myelodysplasia-related': 9,
    'aml, myelodysplasia-related (aml-mr)': 9, 'aml-mr': 9,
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


def get_severity_score(who_class):
    if pd.isna(who_class) or str(who_class).strip() == '':
        return 0
    who_lower = str(who_class).strip().lower()
    if who_lower in SEVERITY_MAP:
        return SEVERITY_MAP[who_lower]
    for key, score in sorted(SEVERITY_MAP.items(), key=lambda x: -len(x[0])):
        if key in who_lower or who_lower in key:
            return score
    if 'aml' in who_lower:
        return 8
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
    return 0


def process_csv_row(row):
    """Convert a CSV row into patient data dict for prediction"""
    patient = {}

    # Direct lab mappings
    lab_fields = {
        'wbc': 'wbc', 'hgb': 'hgb', 'hct': 'hct', 'rbc': 'rbc',
        'mcv': 'mcv', 'rdw': 'rdw', 'plt': 'plt',
        'neutro_perc': 'neutro_perc', 'neutro_count': 'neutro_count',
        'lymph_perc': 'lymph_perc', 'lymph_count': 'lymph_count',
        'mono_perc': 'mono_perc', 'mono_count': 'mono_count',
        'eos_perc': 'eos_perc', 'eos_count': 'eos_count',
        'baso_perc': 'baso_perc', 'baso_count': 'baso_count',
        'blast': 'blast', 'pb_blast_pct': 'pb_blast_pct',
    }

    for csv_col, feat_name in lab_fields.items():
        if csv_col in row.index:
            try:
                patient[feat_name] = float(row[csv_col]) if pd.notna(row[csv_col]) else 0
            except (ValueError, TypeError):
                patient[feat_name] = 0

    # Bone marrow
    bm_fields = {
        'BM_blast_pct': 'BM_blast_pct', 'BM_cell_count': 'BM_cell_count',
        'BM_myelocyte_pct': 'BM_myelocyte_pct',
        'BM_band_neutrophil_pct': 'BM_band_neutrophil_pct',
        'BM_metamyelocyte_pct': 'BM_metamyelocyte_pct',
        'BM_normoblast_pct': 'BM_normoblast_pct',
        'BM_pronormoblast_pct': 'BM_pronormoblast_pct',
        'BM_eosinophil_pct': 'BM_eosinophil_pct',
        'BM_basophil_pct': 'BM_basophil_pct',
        'BM_monocyte_pct': 'BM_monocyte_pct',
        'BM_lymphocyte_pct': 'BM_lymphocyte_pct',
        'BM_plasma_cell_pct': 'BM_plasma_cell_pct',
        'BM_neutrophil_precursors_pct': 'BM_neutrophil_precursors_pct',
        'BM_promyelocyte_pct': 'BM_promyelocyte_pct',
    }

    for csv_col, feat_name in bm_fields.items():
        if csv_col in row.index:
            try:
                patient[feat_name] = float(row[csv_col]) if pd.notna(row[csv_col]) else 0
            except (ValueError, TypeError):
                patient[feat_name] = 0

    # Gene mutations
    for gene in GENE_LIST:
        gene_col = gene
        freq_col = f"{gene}_freq"
        mutated_key = f"{gene}_mutated"
        vaf_key = f"{gene}_vaf"

        if gene_col in row.index:
            val = str(row[gene_col]).strip().lower() if pd.notna(row[gene_col]) else ''
            patient[mutated_key] = 1 if val == 'detected' else 0
        else:
            patient[mutated_key] = 0

        if freq_col in row.index:
            try:
                patient[vaf_key] = float(row[freq_col]) if pd.notna(row[freq_col]) else 0
            except (ValueError, TypeError):
                patient[vaf_key] = 0
        else:
            patient[vaf_key] = 0

    # Cytogenetics
    if 'cytogenetics_results' in row.index:
        cyto = str(row['cytogenetics_results']).lower() if pd.notna(row.get('cytogenetics_results')) else ''
        patient['cyto_normal'] = 1 if 'normal' in cyto else 0
        patient['cyto_complex'] = 1 if 'complex' in cyto or cyto.count('/') >= 3 else 0
        patient['cyto_del5q'] = 1 if 'del(5)' in cyto or '-5' in cyto else 0
        patient['cyto_del7'] = 1 if 'del(7)' in cyto or '-7' in cyto else 0
        patient['cyto_del20q'] = 1 if 'del(20)' in cyto or '20q' in cyto else 0
        patient['cyto_trisomy8'] = 1 if '+8' in cyto or 'trisomy 8' in cyto else 0
        patient['cyto_loss_y'] = 1 if '-y' in cyto else 0
    else:
        for c in ['cyto_normal', 'cyto_complex', 'cyto_del5q', 'cyto_del7',
                   'cyto_del20q', 'cyto_trisomy8', 'cyto_loss_y']:
            patient[c] = 0

    if 'fish_results' in row.index:
        fish = str(row['fish_results']).lower() if pd.notna(row.get('fish_results')) else ''
        patient['fish_normal'] = 1 if 'normal' in fish else 0
        patient['fish_abnormal'] = 1 if fish and 'normal' not in fish else 0
    else:
        patient['fish_normal'] = 0
        patient['fish_abnormal'] = 0

    # Clinical
    if 'Encounter_Number' in row.index:
        try:
            patient['encounter_number'] = float(row['Encounter_Number']) if pd.notna(row['Encounter_Number']) else 1
        except:
            patient['encounter_number'] = 1
    else:
        patient['encounter_number'] = 1

    if 'patient_encounter_total' in row.index:
        try:
            patient['total_encounters'] = float(row['patient_encounter_total']) if pd.notna(row['patient_encounter_total']) else 1
        except:
            patient['total_encounters'] = 1
    else:
        patient['total_encounters'] = 1

    if 'WHO_Snapshot' in row.index:
        patient['current_severity'] = get_severity_score(row['WHO_Snapshot'])
    else:
        patient['current_severity'] = 0

    if 'NGS Done?' in row.index:
        patient['ngs_done'] = 1 if str(row.get('NGS Done?', '')).strip().upper() == 'TRUE' else 0
    else:
        patient['ngs_done'] = 0

    return patient


# ================================================================
# PREDICTION FUNCTION
# ================================================================
def predict(patient_data):
    """Run both models on patient data"""

    hgb = patient_data.get('hgb', 0)
    plt_val = patient_data.get('plt', 0)
    neutro = patient_data.get('neutro_count', 0)

    patient_data['num_cytopenias'] = (
        (1 if hgb < 10 else 0) +
        (1 if plt_val < 100 else 0) +
        (1 if neutro < 1.8 else 0)
    )
    patient_data['severe_anemia'] = 1 if hgb < 8 else 0
    patient_data['moderate_anemia'] = 1 if 8 <= hgb < 10 else 0
    patient_data['severe_thrombocytopenia'] = 1 if plt_val < 50 else 0
    patient_data['moderate_thrombocytopenia'] = 1 if 50 <= plt_val < 100 else 0
    patient_data['severe_neutropenia'] = 1 if neutro < 0.5 else 0
    patient_data['moderate_neutropenia'] = 1 if 0.5 <= neutro < 1.0 else 0

    hr_genes = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
    patient_data['high_risk_mutations'] = sum(patient_data.get(g, 0) for g in hr_genes)

    fav_genes = ['SF3B1_mutated', 'NPM1_mutated', 'CEBPA_mutated']
    patient_data['favorable_mutations'] = sum(patient_data.get(g, 0) for g in fav_genes)

    all_gene_fields = [k for k in patient_data if k.endswith('_mutated')]
    patient_data['total_mutations'] = sum(patient_data.get(g, 0) for g in all_gene_fields)

    blast = patient_data.get('blast', 0)
    bm_blast = patient_data.get('BM_blast_pct', 0)
    patient_data['blast_ratio'] = blast / (bm_blast + 0.1)

    # --- Progression ---
    prog_input = pd.DataFrame([{f: patient_data.get(f, 0) for f in prog_features}])
    prog_input_scaled = pd.DataFrame(
        prog_scaler.transform(prog_input), columns=prog_features
    )
    prog_proba = prog_model.predict_proba(prog_input_scaled)[0]
    raw_risk = float(prog_proba[1]) * 100

    prog_proba = prog_model.predict_proba(prog_input_scaled)[0]
    raw_risk = float(prog_proba[1]) * 100

    # --- CLINICAL CONTEXT ADJUSTMENT ---
    # The ML model predicts future progression from current state.
    # The meaning of "risk" changes based on disease stage:
    # - CHIP/CCUS: Risk of progressing to MDS/AML
    # - MDS: Risk of progressing to higher-grade MDS or AML
    # - AML: Already at end-stage — show treatment-adjusted outcome risk

    current_severity = float(patient_data.get('current_severity', 0))
    bm_blast = float(patient_data.get('BM_blast_pct', 0))
    tp53 = float(patient_data.get('TP53_mutated', 0))
    cyto_complex = float(patient_data.get('cyto_complex', 0))

    hr_mut_count = float(patient_data.get('high_risk_mutations', 0))

    if current_severity >= 8:
        # --- AML PATIENTS ---
        # Already at most advanced stage — reframe as "outcome risk"
        # Based on ELN 2022 adverse features
        # Don't inflate to 99% — show meaningful risk stratification
        adverse_score = 0
        if tp53 == 1: adverse_score += 30
        if cyto_complex == 1: adverse_score += 15
        if float(patient_data.get('cyto_del7', 0)) == 1: adverse_score += 10

        # MDS-related mutations (adverse in ELN 2022)
        for gene in ['RUNX1_mutated', 'ASXL1_mutated', 'EZH2_mutated',
                     'SRSF2_mutated', 'U2AF1_mutated', 'BCOR_mutated', 'STAG2_mutated']:
            if float(patient_data.get(gene, 0)) == 1:
                adverse_score += 5

                # Favorable features reduce risk
        if float(patient_data.get('NPM1_mutated', 0)) == 1 and float(patient_data.get('FLT3_mutated', 0)) == 0:
            adverse_score -= 20
        if float(patient_data.get('CEBPA_mutated', 0)) == 1:
            adverse_score -= 15

            # Blast burden
        if bm_blast >= 50:
            adverse_score += 10
        elif bm_blast >= 30:
            adverse_score += 5

        # Cytopenias severity
        hgb_val = float(patient_data.get('hgb', 14))
        plt_val_adj = float(patient_data.get('plt', 200))
        if hgb_val < 8: adverse_score += 5
        if plt_val_adj < 50: adverse_score += 5

        # Map to risk score: base of 50 (AML is inherently high risk)
        # Range: 30 (favorable AML) to 85 (adverse AML)
        risk_score = max(30, min(50 + adverse_score, 85))

        # Blend with raw ML score
        risk_score = max(risk_score, raw_risk)

        # Set the risk label context
        patient_data['_risk_context'] = 'outcome'

    elif current_severity >= 7:
        # MDS-biTP53 — very high risk of AML transformation
        severity_floor = 60
        blast_adj = 15 if bm_blast >= 10 else (8 if bm_blast >= 5 else 0)
        tp53_adj = 15 if tp53 == 1 and cyto_complex == 1 else (10 if tp53 == 1 else 0)
        mut_adj = min(hr_mut_count * 4, 16)

        clinical_adjusted = severity_floor + blast_adj + tp53_adj + mut_adj
        risk_score = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 90)
        risk_score = max(risk_score, raw_risk)
        patient_data['_risk_context'] = 'progression'

    elif current_severity >= 5:
        # MDS-EB1/EB2, CMML-1/2 — moderate to high progression risk
        severity_floor = 35 if current_severity == 5 else 45
        blast_adj = 15 if bm_blast >= 10 else (8 if bm_blast >= 5 else 0)
        tp53_adj = 20 if tp53 == 1 and cyto_complex == 1 else (12 if tp53 == 1 else (8 if cyto_complex == 1 else 0))
        mut_adj = min(hr_mut_count * 5, 20)

        clinical_adjusted = max(raw_risk, severity_floor) + blast_adj + tp53_adj + mut_adj
        risk_score = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 90)
        risk_score = max(risk_score, raw_risk)
        patient_data['_risk_context'] = 'progression'

    elif current_severity >= 3:
        # MDS-low grade, MPN, CMML-0 — lower progression risk
        severity_floor = 10 if current_severity == 3 else 15
        blast_adj = 8 if bm_blast >= 5 else 0
        tp53_adj = 15 if tp53 == 1 else (8 if cyto_complex == 1 else 0)
        mut_adj = min(hr_mut_count * 4, 12)

        clinical_adjusted = max(raw_risk, severity_floor) + blast_adj + tp53_adj + mut_adj
        risk_score = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 80)
        risk_score = max(risk_score, raw_risk)
        patient_data['_risk_context'] = 'progression'

    else:
        # CHIP, CCUS, not classifiable — use raw ML score with minimal adjustment
        tp53_adj = 10 if tp53 == 1 else 0
        mut_adj = min(hr_mut_count * 3, 10)

        risk_score = min(raw_risk + tp53_adj + mut_adj, 70)
        risk_score = max(risk_score, raw_risk)
        patient_data['_risk_context'] = 'progression'

    risk_score = round(risk_score, 1)
    will_progress = bool(risk_score >= 50 or prog_proba[1] >= optimal_threshold)

    # Determine risk category
    if current_severity >= 8:
        # AML uses different thresholds
        if risk_score < 40:
            risk_category = "FAVORABLE"
            risk_color = "#28a745"
        elif risk_score < 60:
            risk_category = "INTERMEDIATE"
            risk_color = "#ffc107"
        else:
            risk_category = "ADVERSE"
            risk_color = "#dc3545"
    else:
        if risk_score < 30:
            risk_category = "LOW"
            risk_color = "#28a745"
        elif risk_score < 60:
            risk_category = "MEDIUM"
            risk_color = "#ffc107"
        else:
            risk_category = "HIGH"
            risk_color = "#dc3545"
            # Top factors
    top_factors = []
    if hasattr(prog_model, 'feature_importances_'):
        imp = pd.Series(prog_model.feature_importances_, index=prog_features)
        for feat, importance in imp.sort_values(ascending=False).head(10).items():
            val = patient_data.get(feat, 0)
            top_factors.append({
                'feature': str(feat),
                'value': round(float(val), 4) if isinstance(val, float) else clean_value(val),
                'importance': round(float(importance), 4)
            })

    # --- Classification ---
    class_input = pd.DataFrame([{f: patient_data.get(f, 0) for f in class_features}])
    class_input_scaled = pd.DataFrame(
        class_scaler.transform(class_input), columns=class_features
    )
    class_pred = class_model.predict(class_input_scaled)[0]
    class_proba = class_model.predict_proba(class_input_scaled)[0]
    predicted_class = str(class_le.inverse_transform([class_pred])[0])
    confidence = float(max(class_proba)) * 100

    all_probs = []
    proba_series = pd.Series(class_proba, index=class_le.classes_)
    for cls, prob in proba_series.sort_values(ascending=False).items():
        all_probs.append({
            'class': str(cls),
            'probability': round(float(prob) * 100, 1)
        })

    # --- Treatment Recommendation ---
    treatment = get_treatment_recommendation(
        predicted_class, risk_category, risk_score, patient_data
    )

    risk_context = patient_data.get('_risk_context', 'progression')

    return {
        'risk_score': round(risk_score, 1),
        'risk_category': str(risk_category),
        'risk_color': str(risk_color),
        'risk_context': risk_context,
        'will_progress': bool(will_progress),
        'threshold': float(optimal_threshold),
        'predicted_class': str(predicted_class),
        'confidence': round(confidence, 1),
        'all_probabilities': all_probs,
        'top_factors': top_factors,
        'treatment': treatment,
        'model_info': {
            'prog_model': str(prog_name),
            'prog_auc': round(float(prog_auc), 3),
            'class_acc': round(float(class_acc), 3),
        }
    }


# ================================================================
# ROUTES
# ================================================================
@app.route('/')
def home():
    return render_template('index.html',
                           prog_name=prog_name,
                           prog_auc=round(prog_auc, 3),
                           class_acc=round(class_acc, 3),
                           threshold=optimal_threshold)


@app.route('/upload')
def upload_page():
    return render_template('upload.html',
                           prog_name=prog_name,
                           prog_auc=round(prog_auc, 3),
                           class_acc=round(class_acc, 3))


@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except (ValueError, TypeError):
                patient[key] = 0

        result = predict(patient)
        clean_result = json.loads(json.dumps(result, cls=NumpyEncoder))
        return jsonify(clean_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Please upload a CSV file'}), 400

        # Read CSV
        df = pd.read_csv(file, low_memory=False, encoding='latin-1')

        results = []
        for idx, row in df.iterrows():
            try:
                # Get patient identifier
                patient_name = str(row.get('Name', row.get('Anonymous_ID', f'Patient {idx + 1}')))
                encounter = str(row.get('Encounter_Number', ''))
                who_actual = str(row.get('WHO_Snapshot', '')) if pd.notna(row.get('WHO_Snapshot')) else ''

                # Process row into patient data
                patient_data = process_csv_row(row)

                # Run prediction
                result = predict(patient_data)

                # Add patient info
                result['patient_name'] = patient_name
                result['encounter_number'] = encounter
                result['who_actual'] = who_actual
                result['row_index'] = idx + 1

                results.append(result)

            except Exception as e:
                results.append({
                    'patient_name': str(row.get('Name', f'Patient {idx + 1}')),
                    'row_index': idx + 1,
                    'error': str(e)
                })

        clean_results = json.loads(json.dumps(results, cls=NumpyEncoder))
        return jsonify({
            'total_rows': len(df),
            'processed': len(results),
            'results': clean_results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/about')
def about():
    return render_template('about.html',
                           prog_name=prog_name,
                           prog_auc=round(prog_auc, 3),
                           class_acc=round(class_acc, 3),
                           timestamp=models.get('timestamp', 'Unknown'))


# ================================================================
# RUN
# ================================================================

@app.route('/generate_report', methods=['POST'])
def generate_report_route():
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors as rl_colors
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        from io import BytesIO

        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0

        result = predict(patient)

        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle('T', parent=styles['Heading1'], fontSize=20, spaceAfter=4,
                                      textColor=rl_colors.HexColor('#1e3a5f'), alignment=TA_CENTER)
        section_style = ParagraphStyle('S', parent=styles['Heading2'], fontSize=14, spaceAfter=8,
                                        textColor=rl_colors.HexColor('#2563eb'))
        body_style = ParagraphStyle('B', parent=styles['Normal'], fontSize=10, leading=14)
        bullet_style = ParagraphStyle('BL', parent=styles['Normal'], fontSize=10, leftIndent=20, spaceAfter=2)
        disc_style = ParagraphStyle('D', parent=styles['Normal'], fontSize=8,
                                     textColor=rl_colors.HexColor('#dc3545'), spaceBefore=20)

        elements = []
        elements.append(Paragraph("Myeloid Neoplasm Risk Assessment Report", title_style))
        elements.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y %I:%M %p')}", body_style))
        elements.append(HRFlowable(width="100%", thickness=2, color=rl_colors.HexColor('#2563eb')))
        elements.append(Spacer(1, 12))

        # Risk
        elements.append(Paragraph("1. PROGRESSION RISK", section_style))
        risk_data = [['Risk Score', f"{result['risk_score']}%"],
                     ['Category', result['risk_category']],
                     ['Prediction', 'LIKELY TO PROGRESS' if result['will_progress'] else 'LIKELY STABLE']]
        t = Table(risk_data, colWidths=[180, 320])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), rl_colors.HexColor('#f0f4f8')),
            ('GRID', (0,0), (-1,-1), 0.5, rl_colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 8),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 16))

        # Classification
        elements.append(Paragraph("2. WHO/ICC CLASSIFICATION", section_style))
        class_data = [['Predicted', result['predicted_class']], ['Confidence', f"{result['confidence']}%"]]
        for p in result['all_probabilities'][:5]:
            class_data.append([f"  {p['class']}", f"{p['probability']}%"])
        t2 = Table(class_data, colWidths=[180, 320])
        t2.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,1), rl_colors.HexColor('#f0f4f8')),
            ('GRID', (0,0), (-1,-1), 0.5, rl_colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 8),
        ]))
        elements.append(t2)
        elements.append(Spacer(1, 16))

        # Treatment
        elements.append(Paragraph("3. TREATMENT RECOMMENDATION", section_style))
        elements.append(Paragraph(f"<b>{result['treatment']['primary_treatment']}</b>", body_style))
        for d in result['treatment'].get('details', []):
            elements.append(Paragraph(f"• {d}", bullet_style))
        if result['treatment'].get('medications'):
            elements.append(Spacer(1, 8))
            elements.append(Paragraph("<b>Medications:</b>", body_style))
            meds = result['treatment']['medications']
            if isinstance(meds, list):
                for m in meds:
                    elements.append(Paragraph(f"• {m}", bullet_style))
            else:
                elements.append(Paragraph(f"• {meds}", bullet_style))

        # Top factors
        elements.append(Spacer(1, 16))
        elements.append(Paragraph("4. TOP RISK FACTORS", section_style))
        factor_data = [['Feature', 'Value', 'Importance']]
        for f in result['top_factors'][:8]:
            factor_data.append([f['feature'], str(f['value']), f"{f['importance']:.4f}"])
        t3 = Table(factor_data, colWidths=[200, 150, 150])
        t3.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), rl_colors.HexColor('#2563eb')),
            ('TEXTCOLOR', (0,0), (-1,0), rl_colors.white),
            ('GRID', (0,0), (-1,-1), 0.5, rl_colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        elements.append(t3)

        # Disclaimer
        elements.append(Spacer(1, 20))
        elements.append(Paragraph(
            "DISCLAIMER: This report is generated by a machine learning model for RESEARCH PURPOSES ONLY. "  
            "All clinical decisions must be made by qualified healthcare providers.", disc_style))

        doc.build(elements)
        buffer.seek(0)

        return send_file(buffer, mimetype='application/pdf', as_attachment=True,
                         download_name=f'risk_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')

    except ImportError:
        return jsonify({'error': 'reportlab not installed. Run: pip install reportlab'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ================================================================
# ADVANCED FEATURE ROUTES
# ================================================================

# Import advanced features
try:
    from advanced_features import (check_drug_gene_interactions,
                                    predict_with_uncertainty,
                                    find_similar_patients,
                                    generate_fhir_bundle)
    HAS_ADVANCED = True
except ImportError:
    HAS_ADVANCED = False
    print("   ⚠️ advanced_features.py not found — advanced features disabled")


@app.route('/drug_interactions', methods=['POST'])
def drug_interactions():
    """Check drug-gene interactions for detected mutations"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0

        if HAS_ADVANCED:
            result = check_drug_gene_interactions(patient)
        else:
            result = {'error': 'Advanced features not available'}

        return jsonify(json.loads(json.dumps(result, cls=NumpyEncoder)))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_with_ci', methods=['POST'])
def predict_with_ci():
    """Predict with confidence intervals"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0

        if HAS_ADVANCED:
            ci_result = predict_with_uncertainty(prog_model, prog_scaler, prog_features, patient)
        else:
            ci_result = {'error': 'Advanced features not available'}

        return jsonify(json.loads(json.dumps(ci_result, cls=NumpyEncoder)))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/export_fhir', methods=['POST'])
def export_fhir():
    """Export prediction as FHIR R4 Bundle"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0

        result = predict(patient)

        if HAS_ADVANCED:
            fhir_bundle = generate_fhir_bundle(result, patient)
            fhir_json = json.dumps(fhir_bundle, indent=2)

            buffer = BytesIO()
            buffer.write(fhir_json.encode('utf-8'))
            buffer.seek(0)

            return send_file(buffer, mimetype='application/fhir+json',
                             as_attachment=True,
                             download_name=f'fhir_bundle_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        else:
            return jsonify({'error': 'Advanced features not available'}), 500

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/gene_network')
def gene_network():
    """Serve gene interaction data"""
    try:
        if os.path.exists('gene_interactions.json'):
            with open('gene_interactions.json', 'r') as f:
                data = json.load(f)
            return jsonify(data)
        else:
            return jsonify({'error': 'Gene interaction data not computed yet. Run cancer_model_ml.py with the extended research analysis.'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/calculate_ipssr', methods=['POST'])
def api_calculate_ipssr():
    """Calculate IPSS-R score"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0
        result = calculate_ipssr(patient)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/calculate_ipssm', methods=['POST'])
def api_calculate_ipssm():
    """Calculate IPSS-M score"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except:
                patient[key] = 0
        result = calculate_ipssm(patient)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/compare_scoring', methods=['POST'])
def api_compare_scoring():
    """Compare disease-appropriate scoring systems with ML model"""
    try:
        raw_data = request.get_json()

        # Extract predicted_class BEFORE converting to floats
        predicted_class = raw_data.get('predicted_class', None)
        if predicted_class in [None, 'null', '', '0', 0]:
            predicted_class = None

            # Convert remaining fields to floats
        patient = {}
        for key, value in raw_data.items():
            if key == 'predicted_class':
                continue
            try:
                patient[key] = float(value) if value != '' else 0
            except (ValueError, TypeError):
                patient[key] = 0

        # Get disease-specific scores
        disease_scores = get_disease_specific_scores(patient, predicted_class)

        # Get ML prediction with clinical adjustment
        prog_input = pd.DataFrame([{f: patient.get(f, 0) for f in prog_features}])
        prog_input_scaled = pd.DataFrame(
            prog_scaler.transform(prog_input), columns=prog_features
        )
        ml_proba = float(prog_model.predict_proba(prog_input_scaled)[0][1])
        raw_risk = round(ml_proba * 100, 1)

        current_severity = float(patient.get('current_severity', 0))
        bm_blast = float(patient.get('BM_blast_pct', 0))
        tp53 = float(patient.get('TP53_mutated', 0))
        cyto_complex = float(patient.get('cyto_complex', 0))

        hr_genes_list = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                         'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
        hr_mut_count = sum(float(patient.get(g, 0)) for g in hr_genes_list)

        # Apply same clinical context adjustment
        current_severity = float(patient.get('current_severity', 0))
        bm_blast = float(patient.get('BM_blast_pct', 0))
        tp53 = float(patient.get('TP53_mutated', 0))
        cyto_complex = float(patient.get('cyto_complex', 0))

        hr_genes_list = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                         'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
        hr_mut_count = sum(float(patient.get(g, 0)) for g in hr_genes_list)

        if current_severity >= 8:
            adverse_score = 0
            if tp53 == 1: adverse_score += 30
            if cyto_complex == 1: adverse_score += 15
            if float(patient.get('cyto_del7', 0)) == 1: adverse_score += 10
            for gene in ['RUNX1_mutated', 'ASXL1_mutated', 'EZH2_mutated',
                          'SRSF2_mutated', 'U2AF1_mutated', 'BCOR_mutated', 'STAG2_mutated']:
                if float(patient.get(gene, 0)) == 1: adverse_score += 5
            if float(patient.get('NPM1_mutated', 0)) == 1 and float(patient.get('FLT3_mutated', 0)) == 0:
                adverse_score -= 20
            if float(patient.get('CEBPA_mutated', 0)) == 1:
                adverse_score -= 15
            if bm_blast >= 50: adverse_score += 10
            elif bm_blast >= 30: adverse_score += 5
            hgb_val = float(patient.get('hgb', 14))
            plt_val_adj = float(patient.get('plt', 200))
            if hgb_val < 8: adverse_score += 5
            if plt_val_adj < 50: adverse_score += 5
            ml_risk_pct = max(30, min(50 + adverse_score, 85))
            ml_risk_pct = max(ml_risk_pct, raw_risk)
        elif current_severity >= 7:
            severity_floor = 60
            blast_adj = 15 if bm_blast >= 10 else (8 if bm_blast >= 5 else 0)
            tp53_adj = 15 if tp53 == 1 and cyto_complex == 1 else (10 if tp53 == 1 else 0)
            mut_adj = min(hr_mut_count * 4, 16)
            clinical_adjusted = severity_floor + blast_adj + tp53_adj + mut_adj
            ml_risk_pct = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 90)
            ml_risk_pct = max(ml_risk_pct, raw_risk)
        elif current_severity >= 5:
            severity_floor = 35 if current_severity == 5 else 45
            blast_adj = 15 if bm_blast >= 10 else (8 if bm_blast >= 5 else 0)
            tp53_adj = 20 if tp53 == 1 and cyto_complex == 1 else (12 if tp53 == 1 else (8 if cyto_complex == 1 else 0))
            mut_adj = min(hr_mut_count * 5, 20)
            clinical_adjusted = max(raw_risk, severity_floor) + blast_adj + tp53_adj + mut_adj
            ml_risk_pct = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 90)
            ml_risk_pct = max(ml_risk_pct, raw_risk)
        elif current_severity >= 3:
            severity_floor = 10 if current_severity == 3 else 15
            blast_adj = 8 if bm_blast >= 5 else 0
            tp53_adj = 15 if tp53 == 1 else (8 if cyto_complex == 1 else 0)
            mut_adj = min(hr_mut_count * 4, 12)
            clinical_adjusted = max(raw_risk, severity_floor) + blast_adj + tp53_adj + mut_adj
            ml_risk_pct = min(0.6 * clinical_adjusted + 0.4 * raw_risk, 80)
            ml_risk_pct = max(ml_risk_pct, raw_risk)
        else:
            tp53_adj = 10 if tp53 == 1 else 0
            mut_adj = min(hr_mut_count * 3, 10)
            ml_risk_pct = min(raw_risk + tp53_adj + mut_adj, 70)
            ml_risk_pct = max(ml_risk_pct, raw_risk)

        ml_risk_pct = round(ml_risk_pct, 1)

        if current_severity >= 8:
            if ml_risk_pct < 40:
                ml_category = 'Favorable'
                ml_color = '#28a745'
            elif ml_risk_pct < 60:
                ml_category = 'Intermediate'
                ml_color = '#ffc107'
            else:
                ml_category = 'Adverse'
                ml_color = '#dc3545'
        else:
            if ml_risk_pct < 30:
                ml_category = 'Low'
                ml_color = '#28a745'
            elif ml_risk_pct < 60:
                ml_category = 'Medium'
                ml_color = '#ffc107'
            else:
                ml_category = 'High'
                ml_color = '#dc3545'

        disease_scores['ml_model'] = {
            'system': f'ML Model ({prog_name})',
            'risk_score': ml_risk_pct,
            'risk_category': ml_category,
            'color': ml_color,
            'auc': round(float(prog_auc_val), 3),
        }

        return jsonify(json.loads(json.dumps(disease_scores, cls=NumpyEncoder)))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/predict_survival', methods=['POST'])
def api_predict_survival():
    """Predict temporal survival/progression"""
    try:
        data = request.get_json()
        patient = {}
        for key, value in data.items():
            try:
                patient[key] = float(value) if value != '' else 0
            except (ValueError, TypeError):
                patient[key] = 0

        hgb = patient.get('hgb', 0)
        plt_val = patient.get('plt', 0)
        neutro = patient.get('neutro_count', 0)
        patient['num_cytopenias'] = (1 if hgb < 10 else 0) + (1 if plt_val < 100 else 0) + (1 if neutro < 1.8 else 0)

        hr_genes = ['TP53_mutated', 'RUNX1_mutated', 'ASXL1_mutated',
                    'EZH2_mutated', 'SRSF2_mutated', 'U2AF1_mutated']
        patient['high_risk_mutations'] = sum(patient.get(g, 0) for g in hr_genes)
        patient['total_mutations'] = sum(patient.get(k, 0) for k in patient if k.endswith('_mutated'))

        result = predict_survival(survival_data, patient)
        return jsonify(json.loads(json.dumps(result, cls=NumpyEncoder)))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/validation_results')
def validation_results_route():
    """Serve validation comparison results"""
    try:
        results_path = os.path.join('validation_results', 'validation_results.json')
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                data = json.load(f)
            return jsonify(data)
        return jsonify({'error': 'Run cancer_model_ml.py first to generate validation results'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/validation_image/<filename>')
def validation_image(filename):
    """Serve validation plot images"""
    img_path = os.path.join('validation_results', filename)
    if os.path.exists(img_path):
        return send_file(img_path, mimetype='image/png')
    return "Not found", 404
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🏥 Myeloid Neoplasm ML Prediction System")
    print("=" * 50)
    print(f"   Manual Entry:  http://localhost:5000")
    print(f"   CSV Upload:    http://localhost:5000/upload")
    print(f"   About:         http://localhost:5000/about")
    print(f"   Press Ctrl+C to stop")
    print("=" * 50)
    app.run(debug=False, host='127.0.0.1', port=5000)