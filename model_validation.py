"""
Model Validation & Clinical Score Comparison
==============================================
Uses the 10% held-out validation set to compare
ML model against IPSS-R, IPSS-M, CHRS, and ELN 2022.

Generates comparison charts and statistics.
"""

import numpy as np
import pandas as pd
import json
import os
import warnings

warnings.filterwarnings('ignore')

try:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from sklearn.metrics import (roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score,
                             roc_curve, confusion_matrix, classification_report)
from ipssm_calculator import calculate_ipssr, calculate_ipssm
from clinical_scores import (calculate_chrs, calculate_ccus_score,
                             calculate_eln2022, get_disease_specific_scores)


def run_validation(val_df, prog_model, prog_scaler, prog_features,
                   optimal_threshold, output_dir='validation_results'):
    """
    Run comprehensive validation on held-out 10% set.

    Compares ML model against:
    - IPSS-R (for MDS patients)
    - IPSS-M (for MDS patients)
    - CHRS (for CHIP/CCUS patients)
    - ELN 2022 (for AML patients)
    """

    os.makedirs(output_dir, exist_ok=True)
    print("\n" + "=" * 60)
    print("📊 VALIDATION: ML Model vs Clinical Scoring Systems")
    print("=" * 60)
    print(f"   Validation set size: {len(val_df)} cases")

    results = {
        'total_cases': len(val_df),
        'ml_metrics': {},
        'comparisons': {},
        'by_disease': {},
    }

    # ================================================================
    # 1. ML MODEL PERFORMANCE ON VALIDATION SET
    # ================================================================
    print("\n📈 ML Model Performance on Validation Set:")

    # Get features, adding any missing ones as zeros
    available_features = [f for f in prog_features if f in val_df.columns]
    missing_features = [f for f in prog_features if f not in val_df.columns]

    val_features = val_df[available_features].fillna(0).copy()
    for f in missing_features:
        val_features[f] = 0

        # Reorder to match prog_features exactly
    val_features = val_features[prog_features]
    val_scaled = pd.DataFrame(
        prog_scaler.transform(val_features),
        columns=prog_features,
        index=val_df.index
    )

    y_true = val_df['progressed'].values
    y_proba = prog_model.predict_proba(val_scaled)[:, 1]
    y_pred = (y_proba >= optimal_threshold).astype(int)

    try:
        auc = roc_auc_score(y_true, y_proba)
    except:
        auc = 0

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    results['ml_metrics'] = {
        'auc': round(float(auc), 3),
        'accuracy': round(float(acc), 3),
        'precision': round(float(prec), 3),
        'recall': round(float(rec), 3),
        'f1': round(float(f1), 3),
        'threshold': float(optimal_threshold),
        'n_positive': int(y_true.sum()),
        'n_negative': int((1 - y_true).sum()),
    }

    print(f"   AUC:       {auc:.3f}")
    print(f"   Accuracy:  {acc:.3f}")
    print(f"   Precision: {prec:.3f}")
    print(f"   Recall:    {rec:.3f}")
    print(f"   F1:        {f1:.3f}")

    # ================================================================
    # 2. CALCULATE CLINICAL SCORES FOR ALL VALIDATION PATIENTS
    # ================================================================
    print("\n🏥 Calculating clinical scores for validation set...")

    clinical_data = []

    for idx, row in val_df.iterrows():
        patient = {}
        for col in val_df.columns:
            try:
                patient[col] = float(row[col]) if pd.notna(row[col]) else 0
            except (ValueError, TypeError):
                patient[col] = 0

        severity = int(float(patient.get('current_severity',
                                         patient.get('severity_score', 0))))

        entry = {
            'index': idx,
            'severity': severity,
            'progressed': int(y_true[val_df.index.get_loc(idx)]),
            'ml_proba': float(y_proba[val_df.index.get_loc(idx)]),
            'ml_pred': int(y_pred[val_df.index.get_loc(idx)]),
        }

        # Calculate appropriate scores
        try:
            if severity <= 2:
                # CHIP/CCUS
                chrs = calculate_chrs(patient)
                entry['disease_group'] = 'CHIP/CCUS'
                entry['clinical_score'] = chrs['score']
                entry['clinical_category'] = chrs['risk_category']
                entry['clinical_system'] = 'CHRS'
                entry['clinical_normalized'] = chrs['risk_score_normalized']
            elif severity <= 7:
                # MDS
                ipssr = calculate_ipssr(patient)
                ipssm = calculate_ipssm(patient)
                entry['disease_group'] = 'MDS'
                entry['ipssr_score'] = ipssr['score']
                entry['ipssr_category'] = ipssr['risk_category']
                entry['ipssr_normalized'] = ipssr['risk_score_normalized']
                entry['ipssm_score'] = ipssm['score']
                entry['ipssm_category'] = ipssm['risk_category']
                entry['ipssm_normalized'] = ipssm['risk_score_normalized']
                entry['clinical_system'] = 'IPSS-R/M'
                entry['clinical_score'] = ipssm['score']
                entry['clinical_category'] = ipssm['risk_category']
                entry['clinical_normalized'] = ipssm['risk_score_normalized']
            else:
                # AML
                eln = calculate_eln2022(patient)
                entry['disease_group'] = 'AML'
                entry['clinical_score'] = eln['score']
                entry['clinical_category'] = eln['risk_category']
                entry['clinical_system'] = 'ELN 2022'
                entry['clinical_normalized'] = eln['risk_score_normalized']
        except Exception as e:
            entry['disease_group'] = 'Unknown'
            entry['clinical_score'] = 0
            entry['clinical_category'] = 'Unknown'
            entry['clinical_system'] = 'None'
            entry['clinical_normalized'] = 50

        clinical_data.append(entry)

    clinical_df = pd.DataFrame(clinical_data)

    # ================================================================
    # 3. COMPARISON BY DISEASE GROUP
    # ================================================================
    print("\n📊 Comparison by Disease Group:")

    for group in ['CHIP/CCUS', 'MDS', 'AML']:
        group_df = clinical_df[clinical_df['disease_group'] == group]
        if len(group_df) < 5:
            print(f"\n   {group}: Too few cases ({len(group_df)})")
            continue

        print(f"\n   {group} ({len(group_df)} cases):")

        group_results = {
            'n': len(group_df),
            'n_progressed': int(group_df['progressed'].sum()),
        }

        # ML performance in this group
        try:
            group_auc = roc_auc_score(group_df['progressed'], group_df['ml_proba'])
            group_results['ml_auc'] = round(float(group_auc), 3)
            print(f"   ML AUC: {group_auc:.3f}")
        except:
            group_results['ml_auc'] = None
            print(f"   ML AUC: N/A (single class)")

        ml_acc = accuracy_score(group_df['progressed'], group_df['ml_pred'])
        group_results['ml_accuracy'] = round(float(ml_acc), 3)
        print(f"   ML Accuracy: {ml_acc:.3f}")

        # Clinical score correlation with outcome
        clinical_high = (group_df['clinical_normalized'] >= 50).astype(int)
        clinical_acc = accuracy_score(group_df['progressed'], clinical_high)
        group_results['clinical_accuracy'] = round(float(clinical_acc), 3)
        group_results['clinical_system'] = group_df['clinical_system'].mode().values[0] if len(group_df) > 0 else 'N/A'
        print(f"   Clinical ({group_results['clinical_system']}) Accuracy: {clinical_acc:.3f}")

        # Agreement rate
        agreement = (group_df['ml_pred'] == clinical_high).mean()
        group_results['agreement_rate'] = round(float(agreement), 3)
        print(f"   Agreement rate: {agreement:.1%}")

        # Cases where ML and clinical disagree
        disagreements = group_df[group_df['ml_pred'] != clinical_high]
        ml_correct = 0
        clinical_correct = 0
        for _, row in disagreements.iterrows():
            actual = row['progressed']
            if row['ml_pred'] == actual:
                ml_correct += 1
            elif int(clinical_high[row.name]) == actual:
                clinical_correct += 1

        group_results['disagreement_cases'] = len(disagreements)
        group_results['ml_correct_when_disagree'] = ml_correct
        group_results['clinical_correct_when_disagree'] = clinical_correct

        if len(disagreements) > 0:
            print(f"   When they disagree ({len(disagreements)} cases):")
            print(f"     ML correct: {ml_correct}")
            print(f"     Clinical correct: {clinical_correct}")

        results['by_disease'][group] = group_results

        # ================================================================
    # 4. GENERATE COMPARISON PLOTS
    # ================================================================
    if HAS_MPL:
        print("\n📊 Generating validation plots...")
        generate_validation_plots(val_df, clinical_df, y_true, y_proba,
                                  y_pred, results, output_dir)

        # ================================================================
    # 5. SAVE RESULTS
    # ================================================================
    results_path = os.path.join(output_dir, 'validation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n   ✅ Results saved to {results_path}")

    return results


def generate_validation_plots(val_df, clinical_df, y_true, y_proba,
                              y_pred, results, output_dir):
    """Generate comprehensive validation comparison plots"""

    plt.style.use('dark_background')

    # ================================================================
    # Plot 1: ROC Curve — ML Model
    # ================================================================
    try:
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = results['ml_metrics']['auc']

        ax.plot(fpr, tpr, color='#60a5fa', linewidth=2,
                label=f'ML Model (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='Random (AUC = 0.5)')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve — Validation Set', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.set_facecolor('#0f172a')
        fig.patch.set_facecolor('#0f172a')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'roc_curve_validation.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   ✅ ROC curve saved")
    except Exception as e:
        print(f"   ⚠️ ROC curve failed: {e}")

        # ================================================================
    # Plot 2: ML vs Clinical Score Comparison by Disease
    # ================================================================
    try:
        disease_groups = clinical_df['disease_group'].unique()
        disease_groups = [g for g in disease_groups if g != 'Unknown']

        if len(disease_groups) > 0:
            fig, axes = plt.subplots(1, len(disease_groups),
                                     figsize=(6 * len(disease_groups), 6))
            if len(disease_groups) == 1:
                axes = [axes]

            for ax, group in zip(axes, disease_groups):
                gdf = clinical_df[clinical_df['disease_group'] == group]

                if len(gdf) < 2:
                    continue

                group_info = results['by_disease'].get(group, {})
                ml_acc = group_info.get('ml_accuracy', 0)
                clin_acc = group_info.get('clinical_accuracy', 0)
                clin_sys = group_info.get('clinical_system', 'Clinical')

                bars = ax.bar(['ML Model', clin_sys],
                              [ml_acc * 100, clin_acc * 100],
                              color=['#60a5fa', '#f59e0b'],
                              edgecolor='white', linewidth=0.5)

                for bar, val in zip(bars, [ml_acc * 100, clin_acc * 100]):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold',
                            color='white')

                ax.set_ylim(0, 105)
                ax.set_ylabel('Accuracy (%)', fontsize=11)
                ax.set_title(f'{group}\n(n={len(gdf)})', fontsize=13, fontweight='bold')
                ax.set_facecolor('#0f172a')

            fig.patch.set_facecolor('#0f172a')
            fig.suptitle('ML Model vs Clinical Scoring — Accuracy Comparison',
                         fontsize=15, fontweight='bold', color='white', y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'ml_vs_clinical_accuracy.png'),
                        dpi=150, bbox_inches='tight')
            plt.close()
            print("   ✅ ML vs Clinical comparison saved")
    except Exception as e:
        print(f"   ⚠️ Comparison plot failed: {e}")

        # ================================================================
    # Plot 3: Agreement Heatmap
    # ================================================================
    try:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        disease_labels = []
        agreement_rates = []
        ml_aucs = []
        clin_accs = []

        for group in ['CHIP/CCUS', 'MDS', 'AML']:
            info = results['by_disease'].get(group, {})
            if info.get('n', 0) >= 5:
                disease_labels.append(group)
                agreement_rates.append(info.get('agreement_rate', 0) * 100)
                ml_aucs.append((info.get('ml_auc', 0) or 0) * 100)
                clin_accs.append(info.get('clinical_accuracy', 0) * 100)

        if len(disease_labels) > 0:
            x = np.arange(len(disease_labels))
            width = 0.25

            b1 = ax.bar(x - width, ml_aucs, width, label='ML AUC',
                        color='#60a5fa', edgecolor='white', linewidth=0.5)
            b2 = ax.bar(x, clin_accs, width, label='Clinical Accuracy',
                        color='#f59e0b', edgecolor='white', linewidth=0.5)
            b3 = ax.bar(x + width, agreement_rates, width, label='Agreement Rate',
                        color='#34d399', edgecolor='white', linewidth=0.5)

            for bars in [b1, b2, b3]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, height + 1,
                            f'{height:.0f}%', ha='center', fontsize=9, color='white')

            ax.set_xticks(x)
            ax.set_xticklabels(disease_labels, fontsize=12)
            ax.set_ylabel('Score (%)', fontsize=11)
            ax.set_ylim(0, 110)
            ax.set_title('ML Model vs Clinical Scores — Comprehensive Comparison',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.set_facecolor('#0f172a')
            fig.patch.set_facecolor('#0f172a')

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'comprehensive_comparison.png'),
                        dpi=150, bbox_inches='tight')
            plt.close()
            print("   ✅ Comprehensive comparison saved")
    except Exception as e:
        print(f"   ⚠️ Comprehensive comparison failed: {e}")

        # ================================================================
    # Plot 4: ML Risk Score Distribution by Actual Outcome
    # ================================================================
    try:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        stable_proba = y_proba[y_true == 0] * 100
        progressed_proba = y_proba[y_true == 1] * 100

        ax.hist(stable_proba, bins=30, alpha=0.6, color='#34d399',
                label=f'Stable (n={len(stable_proba)})', edgecolor='white', linewidth=0.5)
        ax.hist(progressed_proba, bins=30, alpha=0.6, color='#f87171',
                label=f'Progressed (n={len(progressed_proba)})', edgecolor='white', linewidth=0.5)

        ax.axvline(x=50, color='#f59e0b', linestyle='--', linewidth=2,
                   label='Decision Threshold (50%)')

        ax.set_xlabel('ML Risk Score (%)', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('ML Risk Score Distribution by Actual Outcome',
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.set_facecolor('#0f172a')
        fig.patch.set_facecolor('#0f172a')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'risk_distribution.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   ✅ Risk distribution saved")
    except Exception as e:
        print(f"   ⚠️ Risk distribution failed: {e}")

        # ================================================================
    # Plot 5: Confusion Matrix
    # ================================================================
    try:
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        cm = confusion_matrix(y_true, y_pred)

        im = ax.imshow(cm, cmap='Blues', interpolation='nearest')

        labels = ['Stable', 'Progressed']
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_yticklabels(labels, fontsize=12)
        ax.set_xlabel('Predicted', fontsize=13)
        ax.set_ylabel('Actual', fontsize=13)
        ax.set_title('Confusion Matrix — Validation Set', fontsize=14, fontweight='bold')

        for i in range(2):
            for j in range(2):
                color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        fontsize=24, fontweight='bold', color=color)

        fig.patch.set_facecolor('#0f172a')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   ✅ Confusion matrix saved")
    except Exception as e:
        print(f"   ⚠️ Confusion matrix failed: {e}")

        # ================================================================
    # Plot 6: Summary Dashboard
    # ================================================================
    try:
        fig = plt.figure(figsize=(16, 10))
        fig.patch.set_facecolor('#0f172a')

        # Title
        fig.suptitle('Myeloid Neoplasm ML Model — Validation Dashboard',
                     fontsize=18, fontweight='bold', color='white', y=0.98)

        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

        # Subplot 1: Overall metrics
        ax1 = fig.add_subplot(gs[0, 0])
        metrics = results['ml_metrics']
        metric_names = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1']
        metric_vals = [metrics['auc'], metrics['accuracy'], metrics['precision'],
                       metrics['recall'], metrics['f1']]
        colors_m = ['#60a5fa', '#34d399', '#f59e0b', '#f87171', '#a78bfa']
        bars = ax1.barh(metric_names, [v * 100 for v in metric_vals],
                        color=colors_m, edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, metric_vals):
            ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                     f'{val:.3f}', va='center', fontsize=10, color='white')
        ax1.set_xlim(0, 110)
        ax1.set_title('ML Model Metrics', fontsize=12, fontweight='bold', color='white')
        ax1.set_facecolor('#0f172a')

        # Subplot 2: ROC
        ax2 = fig.add_subplot(gs[0, 1])
        try:
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            ax2.plot(fpr, tpr, color='#60a5fa', linewidth=2)
            ax2.plot([0, 1], [0, 1], 'r--', alpha=0.5)
            ax2.set_title(f'ROC (AUC={metrics["auc"]:.3f})', fontsize=12,
                          fontweight='bold', color='white')
            ax2.set_facecolor('#0f172a')
        except:
            ax2.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=16, color='white')
            ax2.set_facecolor('#0f172a')

            # Subplot 3: Disease breakdown
        ax3 = fig.add_subplot(gs[0, 2])
        disease_counts = clinical_df['disease_group'].value_counts()
        if len(disease_counts) > 0:
            colors_d = ['#60a5fa', '#34d399', '#f87171', '#f59e0b']
            ax3.pie(disease_counts.values, labels=disease_counts.index,
                    colors=colors_d[:len(disease_counts)], autopct='%1.0f%%',
                    textprops={'color': 'white', 'fontsize': 10})
            ax3.set_title('Validation Set by Disease', fontsize=12,
                          fontweight='bold', color='white')

            # Subplot 4: ML vs Clinical by disease
        ax4 = fig.add_subplot(gs[1, :2])
        disease_labels = []
        ml_accs = []
        clin_accs = []
        for group in ['CHIP/CCUS', 'MDS', 'AML']:
            info = results['by_disease'].get(group, {})
            if info.get('n', 0) >= 5:
                disease_labels.append(group)
                ml_accs.append(info.get('ml_accuracy', 0) * 100)
                clin_accs.append(info.get('clinical_accuracy', 0) * 100)

        if len(disease_labels) > 0:
            x = np.arange(len(disease_labels))
            width = 0.35
            ax4.bar(x - width / 2, ml_accs, width, label='ML Model',
                    color='#60a5fa', edgecolor='white', linewidth=0.5)
            ax4.bar(x + width / 2, clin_accs, width, label='Clinical Score',
                    color='#f59e0b', edgecolor='white', linewidth=0.5)
            ax4.set_xticks(x)
            ax4.set_xticklabels(disease_labels, fontsize=11)
            ax4.set_ylabel('Accuracy (%)', fontsize=11)
            ax4.set_title('ML vs Clinical Score Accuracy', fontsize=12,
                          fontweight='bold', color='white')
            ax4.legend(fontsize=10)
            ax4.set_facecolor('#0f172a')

            # Subplot 5: Key findings
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')

        findings = []
        findings.append(f"Validation Set: {results['total_cases']} cases")
        findings.append(f"ML AUC: {metrics['auc']:.3f}")
        findings.append(f"ML Accuracy: {metrics['accuracy']:.1%}")
        findings.append("")
        for group in ['CHIP/CCUS', 'MDS', 'AML']:
            info = results['by_disease'].get(group, {})
            if info.get('n', 0) >= 5:
                findings.append(f"{group} (n={info['n']}):")
                findings.append(f"  Agreement: {info.get('agreement_rate', 0):.1%}")

        y_pos = 0.95
        for line in findings:
            ax5.text(0.1, y_pos, line, fontsize=10, color='white',
                     transform=ax5.transAxes, verticalalignment='top',
                     fontfamily='monospace')
            y_pos -= 0.08

        ax5.set_title('Key Findings', fontsize=12, fontweight='bold', color='white')

        plt.savefig(os.path.join(output_dir, 'validation_dashboard.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   ✅ Validation dashboard saved")

    except Exception as e:
        print(f"   ⚠️ Dashboard failed: {e}")