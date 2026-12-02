Task 3: Cleaning Data
Intern: Malla Sudarsan Sai Sunny  
Track: Data Analytics  
Level / Task: Level 1 — Task 3
---
1. Objective
Demonstrate systematic, professional-grade data cleaning by auditing a messy retail sales dataset, resolving duplicates, missing values, inconsistent labels, mixed date formats, and extreme outliers, and exporting an analysis-ready CSV with full documentation.
2. Files Included
`clean_retail_data.py` — End-to-end data quality report generator, cleaning pipeline, before/after summary table, and CSV exporter.
`clean_retail_data.ipynb` — Interactive Jupyter Notebook executing the full cleaning workflow step by step.
`messy_retail_sales.csv` — Input raw dataset containing injected real-world data quality defects (generated automatically from `Sample - Superstore.csv` or built-in sample data if not already present).
`cleaned_retail_sales.csv` — Final standardized, analysis-ready dataset output by the script.
`before_after_quality_report.csv` — Summary comparison table contrasting row counts, duplicates, and null values before and after cleaning.
3. Data Cleaning Decisions & Rationale
Duplicate Removal: Identified and removed exact duplicate order rows using `drop_duplicates()` so repeated records do not inflate revenue or order volume metrics.
Missing Value Imputation:
Imputed missing `Sales` and `Quantity` values with the median rather than the mean to prevent extreme outliers from skewing central values.
Imputed missing `Segment` and `Region` entries using standardized defaults / mode.
Forward-filled (`ffill`) and back-filled (`bfill`) missing or unparseable `Order_Date` entries to preserve chronological continuity.
Standardization & Type Correction:
Normalized inconsistent categorical strings (`"consumer"`, `"CORP"`, `"home office"`, `"  Consumer "` $\rightarrow$ `"Consumer"`, `"Corporate"`, `"Home Office"`; `"east"`, `"WEST"` $\rightarrow$ `"East"`, `"West"`).
Stripped currency symbols (`$`) from `Sales` and enforced `float`, `int`, `str`, and `datetime64` column data types.
Outlier Detection & Capping (IQR Method):
Replaced invalid non-positive quantities ($\le 0$) with the median.
Applied the Interquartile Range rule ($[Q_1 - 1.5 \times \text{IQR},; Q_3 + 1.5 \times \text{IQR}]$) to cap extreme anomalies in `Sales` and `Quantity` without losing valid order records.
4. How to Run
Install dependencies:
```bash
   pip install pandas numpy
   ```
Run the cleaning pipeline:
```bash
   python clean_retail_data.py
   ```
Verify that `cleaned_retail_sales.csv` and `before_after_quality_report.csv` are generated in the folder.
