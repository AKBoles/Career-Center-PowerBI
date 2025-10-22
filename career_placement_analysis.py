"""
Career Placement Data Analysis Script
======================================
Comprehensive analysis of career placement data including career center effectiveness,
high-need segment identification, predictive modeling, and actionable recommendations.

Requirements: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn
Install: pip install pandas numpy matplotlib seaborn scipy scikit-learn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class CareerPlacementAnalyzer:
    """Comprehensive career placement data analyzer"""

    def __init__(self, csv_path='forecast_data.csv'):
        """Initialize analyzer and load data"""
        self.csv_path = csv_path
        self.df = None
        self.results = {}
        self.visualizations = []

    def load_data(self):
        """Load and preprocess the career placement data"""
        print("=" * 80)
        print("LOADING AND PREPROCESSING DATA")
        print("=" * 80)

        self.df = pd.read_csv(self.csv_path)
        print(f"\nLoaded {len(self.df)} rows and {len(self.df.columns)} columns")

        # Convert string percentages to floats
        percentage_columns = ['Placement Rate', 'Furthering Education Rate', 'Success Rate', 'Placement Velocity']
        for col in percentage_columns:
            if col in self.df.columns:
                self.df[col] = self.df[col].str.rstrip('%').astype('float') / 100.0

        # Ensure numeric columns are properly typed
        numeric_columns = [
            'Num Students', 'Accepted Full Time', 'Seeking Employment',
            'Accepted Furthering Education', 'Seeking Furthering Education',
            'Num Total Success', 'Seeking Success', 'No Response',
            'Attended Career Center Appointment', 'Attended Career Center Event',
            'Average Time to Placement', 'Need Score'
        ]

        for col in numeric_columns:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        # Convert Placement Year to integer
        self.df['Placement Year'] = self.df['Placement Year'].astype(int)

        print("\nData Types:")
        print(self.df.dtypes)
        print("\nBasic Statistics:")
        print(self.df.describe())
        print("\nMissing Values:")
        print(self.df.isnull().sum())

        return self.df

    def calculate_measures(self):
        """Recreate DAX measures as Python functions and validate"""
        print("\n" + "=" * 80)
        print("CALCULATING AND VALIDATING MEASURES")
        print("=" * 80)

        # Create calculated columns for verification
        self.df['Calc_Placement_Rate'] = self.df.apply(
            lambda row: row['Accepted Full Time'] / (row['Accepted Full Time'] + row['Seeking Employment'])
            if (row['Accepted Full Time'] + row['Seeking Employment']) > 0 else 0, axis=1
        )

        self.df['Calc_Furthering_Education_Rate'] = self.df.apply(
            lambda row: row['Accepted Furthering Education'] /
                       (row['Accepted Furthering Education'] + row['Seeking Furthering Education'])
            if (row['Accepted Furthering Education'] + row['Seeking Furthering Education']) > 0 else 0, axis=1
        )

        self.df['Calc_Placement_Velocity'] = self.df.apply(
            lambda row: row['Calc_Placement_Rate'] / row['Average Time to Placement']
            if row['Average Time to Placement'] > 0 else 0, axis=1
        )

        self.df['Calc_Seeking_Percentage'] = self.df.apply(
            lambda row: row['Seeking Employment'] / (row['Accepted Full Time'] + row['Seeking Employment'])
            if (row['Accepted Full Time'] + row['Seeking Employment']) > 0 else 0, axis=1
        )

        self.df['Calc_Need_Score'] = self.df.apply(
            lambda row: (row['Calc_Seeking_Percentage'] * row['Seeking Employment'])
            if row['Calc_Placement_Velocity'] == 0
            else (row['Calc_Seeking_Percentage'] * row['Seeking Employment']) / (row['Calc_Placement_Velocity'] * 2),
            axis=1
        )

        # Compare calculated vs original values
        print("\nMeasure Validation (first 10 rows):")
        comparison = self.df[['Placement Rate', 'Calc_Placement_Rate',
                              'Placement Velocity', 'Calc_Placement_Velocity',
                              'Need Score', 'Calc_Need_Score']].head(10)
        print(comparison)

        return self.df

    def analyze_career_center_effectiveness(self):
        """Analyze career center effectiveness through multiple lenses"""
        print("\n" + "=" * 80)
        print("CAREER CENTER EFFECTIVENESS ANALYSIS")
        print("=" * 80)

        results = {}

        # 1. Correlation Analysis
        print("\n1. CORRELATION ANALYSIS")
        print("-" * 80)

        # Career center engagement indicators
        self.df['Attended_Either'] = (
            (self.df['Attended Career Center Appointment'] > 0) |
            (self.df['Attended Career Center Event'] > 0)
        ).astype(int)

        self.df['Career_Center_Engagement_Rate'] = (
            (self.df['Attended Career Center Appointment'] + self.df['Attended Career Center Event']) /
            self.df['Num Students']
        ).replace([np.inf, -np.inf], 0).fillna(0)

        # Calculate correlations
        correlations = {}
        outcomes = ['Placement Rate', 'Average Time to Placement', 'Success Rate', 'Need Score']
        predictors = ['Attended Career Center Appointment', 'Attended Career Center Event',
                     'Career_Center_Engagement_Rate']

        for predictor in predictors:
            for outcome in outcomes:
                data = self.df[[predictor, outcome]].dropna()
                if len(data) > 2:
                    corr, p_value = pearsonr(data[predictor], data[outcome])
                    correlations[f"{predictor}_vs_{outcome}"] = {
                        'correlation': corr,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    }

        results['correlations'] = correlations

        print("\nKey Correlations (p < 0.05):")
        for key, val in correlations.items():
            if val['significant']:
                print(f"{key}: r={val['correlation']:.3f}, p={val['p_value']:.4f}")

        # 2. Comparative Statistics
        print("\n2. COMPARATIVE STATISTICS")
        print("-" * 80)

        # Group by career center attendance
        self.df['CC_Appointment_Group'] = pd.cut(
            self.df['Attended Career Center Appointment'],
            bins=[-0.1, 0, self.df['Attended Career Center Appointment'].quantile(0.5),
                  self.df['Attended Career Center Appointment'].max()],
            labels=['None', 'Low', 'High']
        )

        grouped_stats = self.df.groupby('CC_Appointment_Group').agg({
            'Placement Rate': ['mean', 'median', 'std'],
            'Average Time to Placement': ['mean', 'median', 'std'],
            'Success Rate': ['mean', 'median', 'std'],
            'Need Score': ['mean', 'median', 'std'],
            'Num Students': 'sum'
        }).round(4)

        results['grouped_stats'] = grouped_stats
        print("\nOutcomes by Career Center Appointment Attendance:")
        print(grouped_stats)

        # 3. Statistical Significance Testing
        print("\n3. STATISTICAL SIGNIFICANCE TESTING")
        print("-" * 80)

        # T-tests: Attended vs Not Attended
        attended_mask = self.df['Attended Career Center Appointment'] > 0

        significance_tests = {}
        for outcome in ['Placement Rate', 'Average Time to Placement', 'Success Rate']:
            attended_data = self.df[attended_mask][outcome].dropna()
            not_attended_data = self.df[~attended_mask][outcome].dropna()

            if len(attended_data) > 0 and len(not_attended_data) > 0:
                t_stat, p_value = stats.ttest_ind(attended_data, not_attended_data)
                significance_tests[outcome] = {
                    'attended_mean': attended_data.mean(),
                    'not_attended_mean': not_attended_data.mean(),
                    'difference': attended_data.mean() - not_attended_data.mean(),
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }

        results['significance_tests'] = significance_tests

        print("\nT-Test Results (Attended Appointments vs Not):")
        for outcome, test in significance_tests.items():
            print(f"\n{outcome}:")
            print(f"  Attended Mean: {test['attended_mean']:.4f}")
            print(f"  Not Attended Mean: {test['not_attended_mean']:.4f}")
            print(f"  Difference: {test['difference']:.4f}")
            print(f"  p-value: {test['p_value']:.4f} {'***SIGNIFICANT***' if test['significant'] else ''}")

        self.results['career_center_effectiveness'] = results
        return results

    def identify_high_need_segments(self):
        """Identify and analyze high-need segments"""
        print("\n" + "=" * 80)
        print("HIGH-NEED SEGMENT IDENTIFICATION")
        print("=" * 80)

        results = {}

        # 1. Rank by Need Score
        print("\n1. TOP 20 HIGHEST NEED SEGMENTS")
        print("-" * 80)

        top_need = self.df.nlargest(20, 'Need Score')[
            ['Placement Year', 'College', 'Student Major', 'Num Students',
             'Seeking Employment', 'Placement Rate', 'Average Time to Placement',
             'Placement Velocity', 'Need Score']
        ].copy()

        results['top_need_segments'] = top_need
        print(top_need.to_string())

        # 2. Anomaly Detection
        print("\n2. ANOMALY DETECTION (STATISTICAL OUTLIERS)")
        print("-" * 80)

        # Z-score based anomaly detection
        from scipy.stats import zscore

        self.df['Need_Score_Zscore'] = np.abs(zscore(self.df['Need Score'].fillna(0)))
        self.df['Placement_Rate_Zscore'] = np.abs(zscore(self.df['Placement Rate'].fillna(0)))
        self.df['Time_to_Placement_Zscore'] = np.abs(zscore(self.df['Average Time to Placement'].fillna(0)))

        # Identify anomalies (z-score > 2.5)
        anomalies = self.df[
            (self.df['Need_Score_Zscore'] > 2.5) |
            (self.df['Placement_Rate_Zscore'] > 2.5) |
            (self.df['Time_to_Placement_Zscore'] > 2.5)
        ][['Placement Year', 'College', 'Student Major', 'Num Students',
           'Placement Rate', 'Average Time to Placement', 'Need Score',
           'Need_Score_Zscore', 'Placement_Rate_Zscore', 'Time_to_Placement_Zscore']]

        results['anomalies'] = anomalies
        print(f"\nFound {len(anomalies)} anomalous segments:")
        print(anomalies.head(10).to_string())

        # 3. Segment Analysis by College and Major
        print("\n3. NEED SCORE BY COLLEGE")
        print("-" * 80)

        college_need = self.df.groupby('College').agg({
            'Need Score': ['mean', 'median', 'max'],
            'Num Students': 'sum',
            'Seeking Employment': 'sum',
            'Placement Rate': 'mean'
        }).round(4).sort_values(('Need Score', 'mean'), ascending=False)

        results['college_need'] = college_need
        print(college_need.head(10))

        print("\n4. NEED SCORE BY MAJOR")
        print("-" * 80)

        major_need = self.df.groupby('Student Major').agg({
            'Need Score': ['mean', 'median', 'max'],
            'Num Students': 'sum',
            'Seeking Employment': 'sum',
            'Placement Rate': 'mean'
        }).round(4).sort_values(('Need Score', 'mean'), ascending=False)

        results['major_need'] = major_need
        print(major_need.head(10))

        # 5. Multi-dimensional risk segmentation
        print("\n5. MULTI-DIMENSIONAL RISK SEGMENTATION")
        print("-" * 80)

        # Create risk categories
        self.df['Risk_Category'] = pd.cut(
            self.df['Need Score'],
            bins=[-0.1,
                  self.df['Need Score'].quantile(0.33),
                  self.df['Need Score'].quantile(0.67),
                  self.df['Need Score'].max()],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )

        risk_summary = self.df.groupby('Risk_Category').agg({
            'Num Students': 'sum',
            'Seeking Employment': 'sum',
            'Placement Rate': 'mean',
            'Average Time to Placement': 'mean',
            'Need Score': 'mean',
            'Attended Career Center Appointment': 'sum',
            'Career_Center_Engagement_Rate': 'mean'
        }).round(4)

        results['risk_summary'] = risk_summary
        print(risk_summary)

        self.results['high_need_segments'] = results
        return results

    def predictive_modeling(self):
        """Build predictive models for placement outcomes"""
        print("\n" + "=" * 80)
        print("PREDICTIVE MODELING")
        print("=" * 80)

        results = {}

        # Prepare data for modeling
        modeling_df = self.df.copy()

        # Encode categorical variables
        le_college = LabelEncoder()
        le_major = LabelEncoder()

        modeling_df['College_Encoded'] = le_college.fit_transform(modeling_df['College'])
        modeling_df['Major_Encoded'] = le_major.fit_transform(modeling_df['Student Major'])
        modeling_df['Year_Numeric'] = modeling_df['Placement Year']

        # Features for prediction
        feature_columns = [
            'College_Encoded', 'Major_Encoded', 'Year_Numeric',
            'Num Students', 'Seeking Employment',
            'Attended Career Center Appointment', 'Attended Career Center Event',
            'Career_Center_Engagement_Rate'
        ]

        # 1. Predict Average Time to Placement
        print("\n1. PREDICTING AVERAGE TIME TO PLACEMENT")
        print("-" * 80)

        # Filter valid data
        valid_data = modeling_df[
            modeling_df['Average Time to Placement'].notna() &
            (modeling_df['Average Time to Placement'] > 0)
        ].copy()

        X = valid_data[feature_columns].fillna(0)
        y = valid_data['Average Time to Placement']

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Random Forest Model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train, y_train)

        # Predictions
        y_pred_train = rf_model.predict(X_train)
        y_pred_test = rf_model.predict(X_test)

        # Metrics
        placement_model_metrics = {
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test)
        }

        results['placement_time_model'] = placement_model_metrics

        print("\nModel Performance:")
        print(f"  Training R²: {placement_model_metrics['train_r2']:.4f}")
        print(f"  Testing R²: {placement_model_metrics['test_r2']:.4f}")
        print(f"  Training RMSE: {placement_model_metrics['train_rmse']:.2f} days")
        print(f"  Testing RMSE: {placement_model_metrics['test_rmse']:.2f} days")
        print(f"  Testing MAE: {placement_model_metrics['test_mae']:.2f} days")

        # Feature Importance
        feature_importance = pd.DataFrame({
            'Feature': feature_columns,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False)

        results['feature_importance'] = feature_importance

        print("\nFeature Importance:")
        print(feature_importance.to_string())

        # 2. Predict Placement Rate
        print("\n2. PREDICTING PLACEMENT RATE")
        print("-" * 80)

        valid_data_pr = modeling_df[modeling_df['Placement Rate'].notna()].copy()

        X_pr = valid_data_pr[feature_columns].fillna(0)
        y_pr = valid_data_pr['Placement Rate']

        X_train_pr, X_test_pr, y_train_pr, y_test_pr = train_test_split(
            X_pr, y_pr, test_size=0.2, random_state=42
        )

        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
        gb_model.fit(X_train_pr, y_train_pr)

        y_pred_train_pr = gb_model.predict(X_train_pr)
        y_pred_test_pr = gb_model.predict(X_test_pr)

        placement_rate_metrics = {
            'train_r2': r2_score(y_train_pr, y_pred_train_pr),
            'test_r2': r2_score(y_test_pr, y_pred_test_pr),
            'train_rmse': np.sqrt(mean_squared_error(y_train_pr, y_pred_train_pr)),
            'test_rmse': np.sqrt(mean_squared_error(y_test_pr, y_pred_test_pr)),
            'train_mae': mean_absolute_error(y_train_pr, y_pred_train_pr),
            'test_mae': mean_absolute_error(y_test_pr, y_pred_test_pr)
        }

        results['placement_rate_model'] = placement_rate_metrics

        print("\nModel Performance:")
        print(f"  Training R²: {placement_rate_metrics['train_r2']:.4f}")
        print(f"  Testing R²: {placement_rate_metrics['test_r2']:.4f}")
        print(f"  Testing RMSE: {placement_rate_metrics['test_rmse']:.4f}")
        print(f"  Testing MAE: {placement_rate_metrics['test_mae']:.4f}")

        # Store models for later use
        self.models = {
            'placement_time': rf_model,
            'placement_rate': gb_model,
            'encoders': {
                'college': le_college,
                'major': le_major
            }
        }

        self.results['predictive_models'] = results
        return results

    def create_visualizations(self):
        """Generate comprehensive visualizations"""
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)

        # Create output directory for visualizations
        import os
        os.makedirs('visualizations', exist_ok=True)

        # 1. Need Score Heatmap by College and Major
        print("\n1. Creating Need Score Heatmap...")

        plt.figure(figsize=(16, 10))
        pivot_need = self.df.pivot_table(
            values='Need Score',
            index='College',
            columns='Student Major',
            aggfunc='mean'
        )

        sns.heatmap(pivot_need, cmap='YlOrRd', annot=False, fmt='.2f',
                   cbar_kws={'label': 'Need Score'})
        plt.title('Need Score Heatmap: College vs Major', fontsize=16, fontweight='bold')
        plt.xlabel('Student Major', fontsize=12)
        plt.ylabel('College', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('visualizations/01_need_score_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Placement Rate Distribution
        print("2. Creating Placement Rate Distribution...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Histogram
        axes[0, 0].hist(self.df['Placement Rate'].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('Placement Rate', fontsize=11)
        axes[0, 0].set_ylabel('Frequency', fontsize=11)
        axes[0, 0].set_title('Distribution of Placement Rates', fontsize=12, fontweight='bold')
        axes[0, 0].axvline(self.df['Placement Rate'].mean(), color='red',
                          linestyle='--', label=f'Mean: {self.df["Placement Rate"].mean():.2%}')
        axes[0, 0].legend()

        # Box plot by year
        self.df.boxplot(column='Placement Rate', by='Placement Year', ax=axes[0, 1])
        axes[0, 1].set_xlabel('Placement Year', fontsize=11)
        axes[0, 1].set_ylabel('Placement Rate', fontsize=11)
        axes[0, 1].set_title('Placement Rate by Year', fontsize=12, fontweight='bold')
        plt.sca(axes[0, 1])
        plt.xticks(rotation=0)

        # Average Time to Placement distribution
        axes[1, 0].hist(self.df['Average Time to Placement'].dropna(), bins=30,
                       edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_xlabel('Average Time to Placement (days)', fontsize=11)
        axes[1, 0].set_ylabel('Frequency', fontsize=11)
        axes[1, 0].set_title('Distribution of Time to Placement', fontsize=12, fontweight='bold')
        axes[1, 0].axvline(self.df['Average Time to Placement'].mean(), color='red',
                          linestyle='--', label=f'Mean: {self.df["Average Time to Placement"].mean():.1f} days')
        axes[1, 0].legend()

        # Success Rate by Risk Category
        if 'Risk_Category' in self.df.columns:
            risk_success = self.df.groupby('Risk_Category')['Success Rate'].mean()
            axes[1, 1].bar(range(len(risk_success)), risk_success.values,
                          tick_label=risk_success.index, alpha=0.7, color='purple')
            axes[1, 1].set_xlabel('Risk Category', fontsize=11)
            axes[1, 1].set_ylabel('Average Success Rate', fontsize=11)
            axes[1, 1].set_title('Success Rate by Risk Category', fontsize=12, fontweight='bold')
            axes[1, 1].tick_params(axis='x', rotation=45)

        plt.suptitle('')
        plt.tight_layout()
        plt.savefig('visualizations/02_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 3. Career Center Impact Analysis
        print("3. Creating Career Center Impact Visualizations...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Scatter: Career Center Appointments vs Placement Rate
        axes[0, 0].scatter(self.df['Career_Center_Engagement_Rate'],
                          self.df['Placement Rate'], alpha=0.5)
        axes[0, 0].set_xlabel('Career Center Engagement Rate', fontsize=11)
        axes[0, 0].set_ylabel('Placement Rate', fontsize=11)
        axes[0, 0].set_title('Career Center Engagement vs Placement Rate',
                            fontsize=12, fontweight='bold')

        # Add trend line
        valid_data = self.df[['Career_Center_Engagement_Rate', 'Placement Rate']].dropna()
        if len(valid_data) > 0:
            z = np.polyfit(valid_data['Career_Center_Engagement_Rate'],
                          valid_data['Placement Rate'], 1)
            p = np.poly1d(z)
            axes[0, 0].plot(valid_data['Career_Center_Engagement_Rate'].sort_values(),
                           p(valid_data['Career_Center_Engagement_Rate'].sort_values()),
                           "r--", alpha=0.8, linewidth=2)

        # Scatter: Career Center Appointments vs Time to Placement
        axes[0, 1].scatter(self.df['Career_Center_Engagement_Rate'],
                          self.df['Average Time to Placement'], alpha=0.5, color='green')
        axes[0, 1].set_xlabel('Career Center Engagement Rate', fontsize=11)
        axes[0, 1].set_ylabel('Average Time to Placement (days)', fontsize=11)
        axes[0, 1].set_title('Career Center Engagement vs Time to Placement',
                            fontsize=12, fontweight='bold')

        # Grouped bar chart: Outcomes by CC Attendance
        if 'CC_Appointment_Group' in self.df.columns:
            grouped = self.df.groupby('CC_Appointment_Group')[
                ['Placement Rate', 'Success Rate']
            ].mean()

            x = np.arange(len(grouped.index))
            width = 0.35

            axes[1, 0].bar(x - width/2, grouped['Placement Rate'], width,
                          label='Placement Rate', alpha=0.8)
            axes[1, 0].bar(x + width/2, grouped['Success Rate'], width,
                          label='Success Rate', alpha=0.8)
            axes[1, 0].set_xlabel('Career Center Appointment Group', fontsize=11)
            axes[1, 0].set_ylabel('Rate', fontsize=11)
            axes[1, 0].set_title('Outcomes by Career Center Attendance',
                                fontsize=12, fontweight='bold')
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(grouped.index, rotation=45, ha='right')
            axes[1, 0].legend()

        # Need Score vs Career Center Engagement
        axes[1, 1].scatter(self.df['Career_Center_Engagement_Rate'],
                          self.df['Need Score'], alpha=0.5, color='red')
        axes[1, 1].set_xlabel('Career Center Engagement Rate', fontsize=11)
        axes[1, 1].set_ylabel('Need Score', fontsize=11)
        axes[1, 1].set_title('Career Center Engagement vs Need Score',
                            fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig('visualizations/03_career_center_impact.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 4. Year-over-Year Trends
        print("4. Creating Year-over-Year Trend Analysis...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        yearly_stats = self.df.groupby('Placement Year').agg({
            'Placement Rate': 'mean',
            'Average Time to Placement': 'mean',
            'Success Rate': 'mean',
            'Need Score': 'mean',
            'Num Students': 'sum'
        })

        # Placement Rate Trend
        axes[0, 0].plot(yearly_stats.index, yearly_stats['Placement Rate'],
                       marker='o', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Year', fontsize=11)
        axes[0, 0].set_ylabel('Average Placement Rate', fontsize=11)
        axes[0, 0].set_title('Placement Rate Trend', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)

        # Time to Placement Trend
        axes[0, 1].plot(yearly_stats.index, yearly_stats['Average Time to Placement'],
                       marker='s', linewidth=2, markersize=8, color='green')
        axes[0, 1].set_xlabel('Year', fontsize=11)
        axes[0, 1].set_ylabel('Average Time to Placement (days)', fontsize=11)
        axes[0, 1].set_title('Time to Placement Trend', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)

        # Success Rate Trend
        axes[1, 0].plot(yearly_stats.index, yearly_stats['Success Rate'],
                       marker='^', linewidth=2, markersize=8, color='purple')
        axes[1, 0].set_xlabel('Year', fontsize=11)
        axes[1, 0].set_ylabel('Average Success Rate', fontsize=11)
        axes[1, 0].set_title('Success Rate Trend', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)

        # Student Volume Trend
        axes[1, 1].bar(yearly_stats.index, yearly_stats['Num Students'], alpha=0.7)
        axes[1, 1].set_xlabel('Year', fontsize=11)
        axes[1, 1].set_ylabel('Total Students', fontsize=11)
        axes[1, 1].set_title('Student Volume by Year', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('visualizations/04_yearly_trends.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 5. Feature Importance (if model exists)
        if hasattr(self, 'results') and 'predictive_models' in self.results:
            print("5. Creating Feature Importance Visualization...")

            feature_imp = self.results['predictive_models']['feature_importance']

            plt.figure(figsize=(10, 6))
            plt.barh(range(len(feature_imp)), feature_imp['Importance'])
            plt.yticks(range(len(feature_imp)), feature_imp['Feature'])
            plt.xlabel('Importance', fontsize=12)
            plt.ylabel('Feature', fontsize=12)
            plt.title('Feature Importance for Placement Time Prediction',
                     fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('visualizations/05_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 6. Top Colleges and Majors by Need Score
        print("6. Creating Top Segments Visualizations...")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Top 10 Colleges by Need Score
        college_need = self.df.groupby('College')['Need Score'].mean().sort_values(ascending=False).head(10)
        axes[0].barh(range(len(college_need)), college_need.values, alpha=0.7, color='coral')
        axes[0].set_yticks(range(len(college_need)))
        axes[0].set_yticklabels(college_need.index, fontsize=9)
        axes[0].set_xlabel('Average Need Score', fontsize=11)
        axes[0].set_title('Top 10 Colleges by Need Score', fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()

        # Top 10 Majors by Need Score
        major_need = self.df.groupby('Student Major')['Need Score'].mean().sort_values(ascending=False).head(10)
        axes[1].barh(range(len(major_need)), major_need.values, alpha=0.7, color='skyblue')
        axes[1].set_yticks(range(len(major_need)))
        axes[1].set_yticklabels(major_need.index, fontsize=9)
        axes[1].set_xlabel('Average Need Score', fontsize=11)
        axes[1].set_title('Top 10 Majors by Need Score', fontsize=12, fontweight='bold')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig('visualizations/06_top_segments.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("\nAll visualizations saved to 'visualizations/' directory")
        print("  - 01_need_score_heatmap.png")
        print("  - 02_distributions.png")
        print("  - 03_career_center_impact.png")
        print("  - 04_yearly_trends.png")
        print("  - 05_feature_importance.png")
        print("  - 06_top_segments.png")

    def generate_recommendations_report(self):
        """Generate comprehensive actionable recommendations"""
        print("\n" + "=" * 80)
        print("GENERATING ACTIONABLE RECOMMENDATIONS REPORT")
        print("=" * 80)

        recommendations = []

        # 1. Career Center Effectiveness Recommendations
        print("\n1. CAREER CENTER EFFECTIVENESS")
        print("-" * 80)

        cc_results = self.results.get('career_center_effectiveness', {})

        # Check if career center attendance improves outcomes
        if 'significance_tests' in cc_results:
            sig_tests = cc_results['significance_tests']

            for outcome, test in sig_tests.items():
                if test['significant'] and test['difference'] > 0:
                    rec = f"✓ Career center appointments show significant positive impact on {outcome}"
                    rec += f" (Δ={test['difference']:.4f}, p={test['p_value']:.4f})"
                    recommendations.append(rec)
                    print(f"  {rec}")

        # Engagement rate analysis
        if 'Career_Center_Engagement_Rate' in self.df.columns:
            avg_engagement = self.df['Career_Center_Engagement_Rate'].mean()
            high_engagement_mask = self.df['Career_Center_Engagement_Rate'] > avg_engagement

            high_engagement_placement = self.df[high_engagement_mask]['Placement Rate'].mean()
            low_engagement_placement = self.df[~high_engagement_mask]['Placement Rate'].mean()

            if high_engagement_placement > low_engagement_placement:
                rec = f"✓ High career center engagement correlates with {((high_engagement_placement - low_engagement_placement) / low_engagement_placement * 100):.1f}% better placement rates"
                recommendations.append(rec)
                print(f"  {rec}")

        # 2. High-Need Segment Recommendations
        print("\n2. HIGH-NEED SEGMENTS REQUIRING INTERVENTION")
        print("-" * 80)

        if 'high_need_segments' in self.results:
            top_need = self.results['high_need_segments']['top_need_segments']

            print(f"\n  PRIORITY INTERVENTIONS (Top 5 Segments):")
            for idx, row in top_need.head(5).iterrows():
                rec = f"  → {row['College']} - {row['Student Major']} ({row['Placement Year']}): "
                rec += f"{int(row['Seeking Employment'])} seeking, "
                rec += f"Placement Rate: {row['Placement Rate']:.1%}, "
                rec += f"Need Score: {row['Need Score']:.2f}"
                recommendations.append(rec)
                print(rec)

            # College-level recommendations
            college_need = self.results['high_need_segments']['college_need']
            top_college = college_need.head(3)

            print(f"\n  TOP COLLEGES NEEDING SUPPORT:")
            for college, data in top_college.iterrows():
                rec = f"  → {college}: Avg Need Score {data[('Need Score', 'mean')]:.2f}, "
                rec += f"{int(data[('Num Students', 'sum')])} students, "
                rec += f"{int(data[('Seeking Employment', 'sum')])} seeking employment"
                recommendations.append(rec)
                print(rec)

        # 3. Predictive Insights
        print("\n3. PREDICTIVE INSIGHTS")
        print("-" * 80)

        if 'predictive_models' in self.results:
            models = self.results['predictive_models']

            if 'feature_importance' in models:
                top_features = models['feature_importance'].head(3)
                print(f"\n  KEY FACTORS PREDICTING PLACEMENT TIME:")
                for idx, row in top_features.iterrows():
                    rec = f"  → {row['Feature']}: {row['Importance']:.3f} importance"
                    recommendations.append(rec)
                    print(rec)

            if 'placement_time_model' in models:
                metrics = models['placement_time_model']
                rec = f"  → Model can predict placement time with {metrics['test_r2']:.1%} accuracy (R²)"
                recommendations.append(rec)
                print(rec)

        # 4. Strategic Recommendations
        print("\n4. STRATEGIC RECOMMENDATIONS")
        print("-" * 80)

        strategic_recs = [
            "Expand career center outreach to high-need segments identified above",
            "Implement early intervention programs for majors with historically low placement rates",
            "Create targeted workshops for colleges with above-average need scores",
            "Establish peer mentoring programs connecting students in high-placement majors with those in lower-placement majors",
            "Develop industry partnerships specifically for high-need majors",
            "Increase career center appointment capacity for peak placement seasons",
            "Create data-driven early warning system using predictive models",
            "Track and analyze career center intervention effectiveness quarterly"
        ]

        for i, rec in enumerate(strategic_recs, 1):
            print(f"  {i}. {rec}")
            recommendations.append(rec)

        # 5. Summary Statistics for Report
        print("\n5. EXECUTIVE SUMMARY STATISTICS")
        print("-" * 80)

        summary_stats = {
            'Total Students': int(self.df['Num Students'].sum()),
            'Total Seeking Employment': int(self.df['Seeking Employment'].sum()),
            'Overall Placement Rate': f"{self.df['Placement Rate'].mean():.2%}",
            'Average Time to Placement': f"{self.df['Average Time to Placement'].mean():.1f} days",
            'Overall Success Rate': f"{self.df['Success Rate'].mean():.2%}",
            'Number of Colleges': self.df['College'].nunique(),
            'Number of Majors': self.df['Student Major'].nunique(),
            'Average Need Score': f"{self.df['Need Score'].mean():.2f}",
            'High Risk Segments': len(self.df[self.df['Risk_Category'] == 'High Risk']) if 'Risk_Category' in self.df.columns else 'N/A',
            'Career Center Engagement Rate': f"{self.df['Career_Center_Engagement_Rate'].mean():.2%}"
        }

        for key, value in summary_stats.items():
            print(f"  {key}: {value}")

        # Save recommendations to file
        with open('recommendations_report.txt', 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CAREER PLACEMENT ANALYSIS - ACTIONABLE RECOMMENDATIONS REPORT\n")
            f.write("=" * 80 + "\n\n")

            f.write("EXECUTIVE SUMMARY\n")
            f.write("-" * 80 + "\n")
            for key, value in summary_stats.items():
                f.write(f"{key}: {value}\n")

            f.write("\n\nDETAILED RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n")
            for i, rec in enumerate(recommendations, 1):
                f.write(f"{i}. {rec}\n")

        print("\n✓ Recommendations report saved to 'recommendations_report.txt'")

        self.results['recommendations'] = {
            'summary_stats': summary_stats,
            'recommendations': recommendations
        }

        return recommendations

    def export_summary_tables(self):
        """Export summary tables to CSV files"""
        print("\n" + "=" * 80)
        print("EXPORTING SUMMARY TABLES")
        print("=" * 80)

        import os
        os.makedirs('exports', exist_ok=True)

        # 1. Top Need Segments
        if 'high_need_segments' in self.results:
            top_need = self.results['high_need_segments']['top_need_segments']
            top_need.to_csv('exports/top_need_segments.csv', index=False)
            print("  ✓ Exported: exports/top_need_segments.csv")

            # College-level summary
            college_need = self.results['high_need_segments']['college_need']
            college_need.to_csv('exports/college_need_summary.csv')
            print("  ✓ Exported: exports/college_need_summary.csv")

            # Major-level summary
            major_need = self.results['high_need_segments']['major_need']
            major_need.to_csv('exports/major_need_summary.csv')
            print("  ✓ Exported: exports/major_need_summary.csv")

            # Risk summary
            risk_summary = self.results['high_need_segments']['risk_summary']
            risk_summary.to_csv('exports/risk_category_summary.csv')
            print("  ✓ Exported: exports/risk_category_summary.csv")

        # 2. Career Center Effectiveness
        if 'career_center_effectiveness' in self.results:
            cc_results = self.results['career_center_effectiveness']

            # Grouped stats
            grouped_stats = cc_results['grouped_stats']
            grouped_stats.to_csv('exports/career_center_grouped_stats.csv')
            print("  ✓ Exported: exports/career_center_grouped_stats.csv")

            # Correlation results
            correlations_df = pd.DataFrame(cc_results['correlations']).T
            correlations_df.to_csv('exports/career_center_correlations.csv')
            print("  ✓ Exported: exports/career_center_correlations.csv")

            # Significance tests
            sig_tests_df = pd.DataFrame(cc_results['significance_tests']).T
            sig_tests_df.to_csv('exports/career_center_significance_tests.csv')
            print("  ✓ Exported: exports/career_center_significance_tests.csv")

        # 3. Yearly trends
        yearly_stats = self.df.groupby('Placement Year').agg({
            'Placement Rate': ['mean', 'median', 'std'],
            'Average Time to Placement': ['mean', 'median', 'std'],
            'Success Rate': ['mean', 'median', 'std'],
            'Need Score': ['mean', 'median', 'std'],
            'Num Students': 'sum',
            'Seeking Employment': 'sum',
            'Career_Center_Engagement_Rate': 'mean'
        }).round(4)
        yearly_stats.to_csv('exports/yearly_trends.csv')
        print("  ✓ Exported: exports/yearly_trends.csv")

        # 4. Full processed dataset
        self.df.to_csv('exports/full_processed_data.csv', index=False)
        print("  ✓ Exported: exports/full_processed_data.csv")

        # 5. Summary statistics
        if 'recommendations' in self.results:
            summary_df = pd.DataFrame([self.results['recommendations']['summary_stats']])
            summary_df.to_csv('exports/executive_summary.csv', index=False)
            print("  ✓ Exported: exports/executive_summary.csv")

        print("\n✓ All summary tables exported to 'exports/' directory")

    def run_full_analysis(self):
        """Execute complete analysis pipeline"""
        print("\n" + "=" * 80)
        print("CAREER PLACEMENT DATA COMPREHENSIVE ANALYSIS")
        print("=" * 80)
        print(f"Timestamp: {pd.Timestamp.now()}")
        print("=" * 80)

        # Execute analysis pipeline
        self.load_data()
        self.calculate_measures()
        self.analyze_career_center_effectiveness()
        self.identify_high_need_segments()
        self.predictive_modeling()
        self.create_visualizations()
        self.generate_recommendations_report()
        self.export_summary_tables()

        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE!")
        print("=" * 80)
        print("\nOutputs Generated:")
        print("  📊 Visualizations: visualizations/")
        print("  📄 Recommendations: recommendations_report.txt")
        print("  📈 Summary Tables: exports/")
        print("\nNext Steps:")
        print("  1. Review visualizations for key insights")
        print("  2. Read recommendations_report.txt for actionable items")
        print("  3. Share summary tables with stakeholders")
        print("  4. Implement high-priority interventions")
        print("=" * 80)


def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = CareerPlacementAnalyzer('forecast_data.csv')

    # Run full analysis
    analyzer.run_full_analysis()

    return analyzer


if __name__ == "__main__":
    analyzer = main()
