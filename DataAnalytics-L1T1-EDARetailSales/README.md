Task 1: Exploratory Data Analysis (EDA) on Retail Sales Data
Intern: Malla Sudarsan Sai Sunny  
Track: Data Analytics  
Level / Task: Level 1 — Task 1
---
1. Objective
Perform an end-to-end Exploratory Data Analysis (EDA) on the Superstore retail sales dataset to examine sales performance across time, customer segments, regions, and product categories, and translate those findings into actionable business recommendations.
2. Dataset Overview
Dataset: Superstore Sales Dataset (`Sample - Superstore.csv` / `superstore.csv`)
Key Fields Analyzed: `Order Date`, `Segment`, `Region`, `Category`, `Sub-Category`, `Product Name`, `Sales`, `Quantity`, `Discount`, and `Profit`.
3. Analytical Workflow
Data Loading & Inspection: Verified dataset dimensions, data types, missing values, and duplicate records, and parsed `Order Date` into `YearMonth` and `Quarter` periods.
Descriptive Statistics: Computed count, mean, median, mode, standard deviation, min, and max across all numerical columns (`Sales`, `Quantity`, `Discount`, `Profit`).
Time-Series Analysis: Plotted monthly and quarterly total sales trends to identify seasonality and peak revenue periods.
Customer Segment & Regional Analysis: Evaluated order volume and total revenue across `Consumer`, `Corporate`, and `Home Office` segments as well as geographic regions (`West`, `East`, `Central`, `South`).
Product & Category Performance: Identified the Top 10 revenue-generating products and compared total sales across `Technology`, `Office Supplies`, and `Furniture`.
Correlation & Profitability Deep-Dive: Built a numerical correlation heatmap and analyzed `Discount` vs. `Profit` across categories to pinpoint margin erosion.
4. Key Insights & Business Recommendations
Align Inventory with Seasonal Peaks: Sales consistently surge during Q4 (November–December). Increase safety stock and promotional readiness ahead of Q4 to prevent stockouts on high-velocity SKUs.
Enforce Discount Guardrails: Orders with discounts above $20%$ frequently yield negative profit, especially in `Furniture`. Introduce approval thresholds or minimum-margin caps on heavy discounting.
Prioritize High-Margin Categories & Top SKUs: Concentrate marketing budget and bundle offers around top-performing `Technology` and `Office Supplies` products while auditing loss-making sub-categories (such as `Tables`).
5. How to Run
```bash
pip install pandas numpy matplotlib seaborn
jupyter notebook eda_retail_sales.ipynb
```
