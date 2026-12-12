import pandas as pd
import re


def merge_cancer_data(multi_case_file, hie_file, output_file):
    """
    Merges two cancer data files:
    - multi_case_file: Multiple cases per patient (bone marrow biopsies, etc.)
      Case identifier: Accession (or Anonymous_Accession) with suffix like -06
      Patient match: Name + DOB
    - hie_file: Deduplicated patient-level data (HIE sheet)
      Patient match: Patient Name + DOB

    Merges HIE data onto the LAST (most recent) case per patient.
    """

    # =========================================================
    # 1. READ BOTH FILES
    # =========================================================
    def read_file(filepath):
        if filepath.endswith('.csv'):
            return pd.read_csv(filepath, low_memory=False)
        else:
            return pd.read_excel(filepath)

    df_multi = read_file(multi_case_file)
    df_hie = read_file(hie_file)

    print("=" * 70)
    print("CANCER DATA MERGE REPORT")
    print("=" * 70)
    print(f"\nMulti-case file: {multi_case_file}")
    print(f"  → Rows: {df_multi.shape[0]}, Columns: {df_multi.shape[1]}")
    print(f"\nHIE (deduplicated) file: {hie_file}")
    print(f"  → Rows: {df_hie.shape[0]}, Columns: {df_hie.shape[1]}")

    # =========================================================
    # 2. STANDARDIZE NAME + DOB FOR MATCHING
    # =========================================================
    def clean_name(name):
        """Standardize name: lowercase, strip whitespace, remove extra spaces"""
        if pd.isna(name):
            return ''
        return re.sub(r'\s+', ' ', str(name).strip().lower())

    def clean_dob(dob):
        """Standardize DOB to string for matching"""
        if pd.isna(dob):
            return ''
        return str(dob).strip()

    # Multi-case sheet has "Name" and "DOB"
    df_multi['_match_name'] = df_multi['Name'].apply(clean_name)
    df_multi['_match_dob'] = df_multi['DOB'].apply(clean_dob)
    df_multi['_match_key'] = df_multi['_match_name'] + '|' + df_multi['_match_dob']

    # HIE sheet has "Patient Name" and "DOB"
    df_hie['_match_name'] = df_hie['Patient Name'].apply(clean_name)
    df_hie['_match_dob'] = df_hie['DOB'].apply(clean_dob)
    df_hie['_match_key'] = df_hie['_match_name'] + '|' + df_hie['_match_dob']

    # Count unique patients
    multi_patients = set(df_multi['_match_key'].unique())
    hie_patients = set(df_hie['_match_key'].unique())

    print(f"\n  Multi-case unique patients: {len(multi_patients)}")
    print(f"  HIE unique patients:        {len(hie_patients)}")

    # =========================================================
    # 3. EXTRACT CASE SUFFIX FROM ACCESSION NUMBER
    #    e.g., "XXXXX-06" -> 6, "YY-HM-NNNNNN" -> try last segment
    # =========================================================
    def extract_suffix(accession):
        """
        Extracts the chronological suffix from accession numbers.
        Handles formats like:
          XXXXX-06 -> 6
          YY-HM-YY-NNNN -> tries last numeric segment
        """
        if pd.isna(accession):
            return 0
        val = str(accession).strip()

        # Try to find the last segment after the last hyphen
        parts = val.split('-')
        # Work backwards to find a numeric suffix
        for part in reversed(parts):
            part_clean = part.strip()
            if part_clean.isdigit():
                return int(part_clean)

        # If nothing found, try the Encounter_Number if available
        return 0

    # Try Anonymous_Accession first, fall back to Accession
    accession_col = 'Anonymous_Accession' if 'Anonymous_Accession' in df_multi.columns else 'Accession'
    df_multi['_case_suffix'] = df_multi[accession_col].apply(extract_suffix)

    # If Encounter_Number exists and is more reliable for ordering, use it as tiebreaker
    if 'Encounter_Number' in df_multi.columns:
        df_multi['_encounter_num'] = pd.to_numeric(
            df_multi['Encounter_Number'], errors='coerce'
        ).fillna(0).astype(int)

        # Use encounter number as primary sort, suffix as secondary
        df_multi['_sort_key'] = (
                df_multi['_encounter_num'] * 1000 + df_multi['_case_suffix']
        )
    else:
        df_multi['_sort_key'] = df_multi['_case_suffix']

    # Also try Date_of_Collection as additional ordering
    if 'Date_of_Collection' in df_multi.columns:
        df_multi['_collection_date'] = pd.to_datetime(
            df_multi['Date_of_Collection'], errors='coerce'
        )
    elif 'Date of Collection - Pathology Report' in df_multi.columns:
        df_multi['_collection_date'] = pd.to_datetime(
            df_multi['Date of Collection - Pathology Report'], errors='coerce'
        )

    # =========================================================
    # 4. FIND THE LAST CASE PER PATIENT
    # =========================================================
    # Use _collection_date if available, otherwise _sort_key
    if '_collection_date' in df_multi.columns:
        # Fill NaT with a very early date so they don't get picked as "last"
        df_multi['_collection_date_filled'] = df_multi['_collection_date'].fillna(
            pd.Timestamp('1900-01-01')
        )
        # Sort by date then suffix to find true last
        df_multi = df_multi.sort_values(
            by=['_match_key', '_collection_date_filled', '_sort_key']
        ).reset_index(drop=True)

        last_case_idx = df_multi.groupby('_match_key').tail(1).index
    else:
        last_case_idx = df_multi.groupby('_match_key')['_sort_key'].idxmax()

    df_multi['_is_last_case'] = False
    df_multi.loc[last_case_idx, '_is_last_case'] = True

    # Stats
    patients_single = (df_multi.groupby('_match_key').size() == 1).sum()
    patients_multiple = (df_multi.groupby('_match_key').size() > 1).sum()

    print(f"\n--- Case Distribution ---")
    print(f"  Patients with single case:    {patients_single}")
    print(f"  Patients with multiple cases: {patients_multiple}")
    print(f"  Total cases (rows):           {len(df_multi)}")
    print(f"  Last cases identified:        {df_multi['_is_last_case'].sum()}")

    # =========================================================
    # 5. CHECK PATIENT MATCHING
    # =========================================================
    only_in_multi = multi_patients - hie_patients
    only_in_hie = hie_patients - multi_patients
    in_both = multi_patients & hie_patients

    print(f"\n--- Patient Matching (by Name + DOB) ---")
    print(f"  Matched in both files:              {len(in_both)}")
    print(f"  ONLY in multi-case:                 {len(only_in_multi)}")
    print(f"  ONLY in HIE:                        {len(only_in_hie)}")

    if only_in_multi and len(only_in_multi) <= 20:
        print(f"\n  Unmatched multi-case patients:")
        for key in sorted(only_in_multi):
            print(f"    - {key}")

    if only_in_hie and len(only_in_hie) <= 20:
        print(f"\n  Unmatched HIE patients:")
        for key in sorted(only_in_hie):
            print(f"    - {key}")

    # =========================================================
    # 6. HANDLE OVERLAPPING COLUMNS
    # =========================================================
    overlapping = (set(df_multi.columns) & set(df_hie.columns)) - {'_match_key'}
    if overlapping:
        print(f"\n  ⚠️  {len(overlapping)} overlapping columns found")
        print(f"      Multi-case version kept as-is")
        print(f"      HIE version gets '_hie' suffix")

    # =========================================================
    # 7. MERGE HIE DATA ONTO LAST CASE ONLY
    # =========================================================
    df_last = df_multi[df_multi['_is_last_case']].copy()
    df_not_last = df_multi[~df_multi['_is_last_case']].copy()

    # Drop HIE helper columns before merge to avoid conflicts
    hie_merge_cols = [col for col in df_hie.columns if not col.startswith('_')]
    hie_merge_cols_plus_key = ['_match_key'] + [
        c for c in hie_merge_cols if c != '_match_key'
    ]

    df_last_merged = pd.merge(
        df_last,
        df_hie[hie_merge_cols_plus_key],
        on='_match_key',
        how='left',
        suffixes=('', '_hie')
    )

    # Add empty columns to non-last cases
    new_cols = [col for col in df_last_merged.columns
                if col not in df_not_last.columns]
    for col in new_cols:
        df_not_last[col] = pd.NA

    # =========================================================
    # 8. COMBINE, SORT, AND CLEAN UP
    # =========================================================
    df_final = pd.concat([df_last_merged, df_not_last], ignore_index=True)

    # Sort by patient then chronological order
    sort_cols = ['_match_key']
    if '_collection_date' in df_final.columns:
        sort_cols.append('_collection_date')
    sort_cols.append('_sort_key')

    df_final = df_final.sort_values(by=sort_cols).reset_index(drop=True)

    # Drop all helper columns
    helper_cols = [c for c in df_final.columns if c.startswith('_')]
    df_final.drop(columns=helper_cols, inplace=True, errors='ignore')

    # =========================================================
    # 9. SAVE OUTPUT
    # =========================================================
    if output_file.endswith('.csv'):
        df_final.to_csv(output_file, index=False)
    else:
        # For very large files, xlsx may be slow
        try:
            df_final.to_excel(output_file, index=False, engine='openpyxl')
        except Exception as e:
            # Fall back to CSV if Excel fails
            csv_fallback = output_file.replace('.xlsx', '.csv')
            print(f"\n  ⚠️  Excel save failed ({e}), saving as CSV: {csv_fallback}")
            df_final.to_csv(csv_fallback, index=False)
            output_file = csv_fallback

    print(f"\n{'=' * 70}")
    print(f"✅ MERGE COMPLETE")
    print(f"  Output file:  {output_file}")
    print(f"  Final shape:  {df_final.shape[0]} rows × {df_final.shape[1]} columns")
    print(f"{'=' * 70}")

    return df_final


# =============================================================
# RUN IT
# =============================================================
if __name__ == "__main__":

    # ======== UPDATE THESE 3 PATHS ========
    MULTI_CASE_FILE = "multi_case_data.csv"  # Your multi-case file
    HIE_FILE = "hie_deduplicated.csv"  # Your HIE file
    OUTPUT_FILE = "merged_cancer_data.csv"  # Output (use .csv for large files)
    # =======================================

    df_result = merge_cancer_data(
        multi_case_file=MULTI_CASE_FILE,
        hie_file=HIE_FILE,
        output_file=OUTPUT_FILE
    )

    # Quick preview
    preview_cols = ['Name', 'DOB', 'Anonymous_Accession']

    # Add HIE columns if they exist
    for col in ['Patient Name', 'Date of Expiration', 'Date of Followup',
                'Related Meds', 'Patient Name_hie']:
        if col in df_result.columns:
            preview_cols.append(col)

    available_cols = [c for c in preview_cols if c in df_result.columns]
    print("\n--- Preview ---")
    print(df_result[available_cols].head(15).to_string())