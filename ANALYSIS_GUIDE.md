# Career Placement Analysis Guide

## Overview
This comprehensive Python analysis script analyzes career placement data to identify trends, evaluate career center effectiveness, detect high-need segments, and provide actionable recommendations.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data
Place your `forecast_data.csv` file in the same directory as the script. The CSV should have these columns:
- Placement Year
- College
- Student Major
- Num Students
- Accepted Full Time
- Seeking Employment
- Placement Rate (percentage string, e.g., "85.5%")
- Accepted Furthering Education
- Seeking Furthering Education
- Furthering Education Rate (percentage string)
- Num Total Success
- Seeking Success
- Success Rate (percentage string)
- No Response
- Attended Career Center Appointment
- Attended Career Center Event
- Average Time to Placement
- Placement Velocity (percentage string)
- Need Score

### 3. Run the Analysis
```bash
python career_placement_analysis.py
```

## What the Script Does

### 1. Data Loading & Preprocessing
- Loads CSV data
- Converts percentage strings to floats
- Validates data types
- Reports missing values and basic statistics

### 2. Measure Calculations
Recreates key measures as Python functions:
- **Placement Rate** = Accepted Full Time / (Accepted Full Time + Seeking Employment)
- **Furthering Education Rate** = Accepted Graduate School / (Accepted Graduate School + Seeking Graduate School)
- **Placement Velocity** = Placement Rate / Average Time to Placement
- **Seeking Percentage** = Seeking Employment / (Accepted Full Time + Seeking Employment)
- **Need Score** = IF(Placement Velocity == 0, Seeking Percentage × Seeking Employment, (Seeking Percentage × Seeking Employment) / (Placement Velocity × 2))

### 3. Career Center Effectiveness Analysis
- **Correlation Analysis**: Examines relationships between career center engagement and outcomes
- **Comparative Statistics**: Groups data by career center attendance levels
- **Significance Testing**: T-tests to determine if career center attendance significantly impacts outcomes

### 4. High-Need Segment Identification
- Ranks segments by Need Score
- Detects statistical anomalies (outliers)
- Analyzes need by college and major
- Creates multi-dimensional risk segmentation (Low/Medium/High Risk)

### 5. Predictive Modeling
- **Placement Time Prediction**: Random Forest model to predict average time to placement
- **Placement Rate Prediction**: Gradient Boosting model to predict placement rates
- **Feature Importance Analysis**: Identifies key factors influencing outcomes
- Model performance metrics (R², RMSE, MAE)

### 6. Visualizations
Generates professional visualizations saved to `visualizations/`:
1. **Need Score Heatmap**: College vs Major heatmap
2. **Distributions**: Placement rates, time to placement, success rates
3. **Career Center Impact**: Scatter plots and grouped comparisons
4. **Yearly Trends**: Time series analysis of key metrics
5. **Feature Importance**: Model feature importance rankings
6. **Top Segments**: Top colleges and majors by need score

### 7. Recommendations Report
Generates `recommendations_report.txt` with:
- Executive summary statistics
- Career center effectiveness findings
- Priority intervention segments
- Predictive insights
- Strategic recommendations

### 8. Data Exports
Exports summary tables to `exports/`:
- `top_need_segments.csv` - Top 20 segments by need score
- `college_need_summary.csv` - College-level statistics
- `major_need_summary.csv` - Major-level statistics
- `risk_category_summary.csv` - Risk segmentation summary
- `career_center_grouped_stats.csv` - Career center effectiveness stats
- `career_center_correlations.csv` - Correlation analysis results
- `career_center_significance_tests.csv` - Statistical test results
- `yearly_trends.csv` - Year-over-year trends
- `full_processed_data.csv` - Complete processed dataset
- `executive_summary.csv` - Key metrics summary

## Output Structure

After running the analysis, you'll have:

```
Career-Center-PowerBI/
├── forecast_data.csv                    # Your input data
├── career_placement_analysis.py         # Analysis script
├── requirements.txt                     # Python dependencies
├── ANALYSIS_GUIDE.md                   # This guide
├── recommendations_report.txt           # Generated recommendations
├── visualizations/                      # Generated charts
│   ├── 01_need_score_heatmap.png
│   ├── 02_distributions.png
│   ├── 03_career_center_impact.png
│   ├── 04_yearly_trends.png
│   ├── 05_feature_importance.png
│   └── 06_top_segments.png
└── exports/                            # CSV exports
    ├── top_need_segments.csv
    ├── college_need_summary.csv
    ├── major_need_summary.csv
    ├── risk_category_summary.csv
    ├── career_center_grouped_stats.csv
    ├── career_center_correlations.csv
    ├── career_center_significance_tests.csv
    ├── yearly_trends.csv
    ├── full_processed_data.csv
    └── executive_summary.csv
```

## Interpreting Results

### Need Score
Higher need scores indicate segments requiring more intervention:
- High seeking employment numbers
- Low placement rates
- Long time to placement
- Low placement velocity

### Career Center Effectiveness
Look for:
- Positive correlations between attendance and placement rates
- Statistically significant differences (p < 0.05)
- Engagement rate impact on outcomes

### Risk Categories
- **Low Risk**: Below 33rd percentile in need score
- **Medium Risk**: 33rd-67th percentile
- **High Risk**: Above 67th percentile (priority intervention)

### Predictive Models
- **R² Score**: Higher is better (>0.7 is good)
- **RMSE**: Lower is better (prediction error)
- **Feature Importance**: Higher values indicate stronger predictive power

## Customization

### Modify Analysis Parameters
Edit the `CareerPlacementAnalyzer` class methods to:
- Change risk category thresholds
- Adjust statistical significance levels
- Modify visualization styles
- Add custom metrics

### Add New Analyses
Create new methods in the class:
```python
def custom_analysis(self):
    # Your custom analysis code
    results = {}
    # ... analysis logic ...
    self.results['custom_analysis'] = results
    return results
```

Then add to the pipeline in `run_full_analysis()`:
```python
self.custom_analysis()
```

## Troubleshooting

### Common Issues

**Missing Dependencies**
```bash
pip install --upgrade pandas numpy matplotlib seaborn scipy scikit-learn
```

**CSV Not Found**
Ensure `forecast_data.csv` is in the same directory as the script.

**Memory Issues with Large Datasets**
- Process data in chunks
- Reduce visualization resolution
- Use sampling for exploratory analysis

**Percentage Format Errors**
Ensure percentage columns contain strings like "85.5%" not decimals or plain numbers.

## Advanced Usage

### Programmatic Access
```python
from career_placement_analysis import CareerPlacementAnalyzer

# Initialize
analyzer = CareerPlacementAnalyzer('forecast_data.csv')

# Run individual components
analyzer.load_data()
analyzer.calculate_measures()
cc_results = analyzer.analyze_career_center_effectiveness()

# Access results
print(analyzer.results['career_center_effectiveness'])

# Access processed data
df = analyzer.df
```

### Batch Processing
Process multiple files:
```python
import glob

for file in glob.glob('*.csv'):
    analyzer = CareerPlacementAnalyzer(file)
    analyzer.run_full_analysis()
```

## Next Steps

1. **Review Outputs**: Examine visualizations and recommendations report
2. **Validate Findings**: Cross-check insights with domain experts
3. **Implement Interventions**: Act on high-priority recommendations
4. **Track Progress**: Re-run analysis quarterly to measure improvement
5. **Refine Models**: Update predictive models with new data

## Support

For issues or questions:
1. Check this guide
2. Review console output for error messages
3. Verify data format matches specifications
4. Check Python and package versions

## Version Requirements
- Python 3.8+
- pandas 1.5+
- numpy 1.23+
- matplotlib 3.6+
- seaborn 0.12+
- scipy 1.9+
- scikit-learn 1.2+
