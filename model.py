import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from data_loader import load_sales_data, aggregate_to_monthly
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class SalesPredictor:
    def __init__(self, data=None, use_synthetic=True):
        if data is None:
            self.raw_data = load_sales_data(use_synthetic=use_synthetic)
        else:
            self.raw_data = data

        # Determine data level
        self.is_cafe_level = 'Cafe Name' in self.raw_data.columns

        if self.is_cafe_level:
            self.monthly_data = aggregate_to_monthly(self.raw_data)
            self.data = self.raw_data.copy()
        else:
            self.data = self.raw_data.copy()
            self.monthly_data = self.data

        self.models = {}
        self.is_trained = False
        self.feature_importance = {}

    def prepare_features(self):
        """Prepare features for ML models"""
        if self.is_cafe_level:
            # Cafe-level features
            df = self.data.copy()

            # Date features
            df['Month'] = df['Sales Date'].dt.month
            df['Day'] = df['Sales Date'].dt.day
            df['DayOfWeek'] = df['Sales Date'].dt.dayofweek
            df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
            df['Quarter'] = df['Sales Date'].dt.quarter

            # Seasonal features
            df['Season'] = df['Month'].map({
                12: 'Winter', 1: 'Winter', 2: 'Winter',
                3: 'Spring', 4: 'Spring', 5: 'Spring',
                6: 'Summer', 7: 'Summer', 8: 'Summer',
                9: 'Monsoon', 10: 'Monsoon', 11: 'Monsoon'
            })

            # Encode categorical variables
            le_city = LabelEncoder()
            le_location = LabelEncoder()
            le_cafe = LabelEncoder()
            le_season = LabelEncoder()

            df['City_Encoded'] = le_city.fit_transform(df['City'])
            df['Location_Encoded'] = le_location.fit_transform(df['Cafe Location'])
            df['Cafe_Encoded'] = le_cafe.fit_transform(df['Cafe Name'])
            df['Season_Encoded'] = le_season.fit_transform(df['Season'])

            # Features for prediction
            feature_cols = [
                'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Quarter',
                'City_Encoded', 'Location_Encoded', 'Cafe_Encoded', 'Season_Encoded',
                'Ticket Price', 'Quantity'
            ]

            X = df[feature_cols]
            y = df['Sales Amount']

            return X, y, df

        else:
            # Monthly aggregated features
            df = self.monthly_data.copy()

            # Create month index
            month_map = {
                'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5,
                'June': 6, 'July': 7, 'August': 8, 'September': 9
            }
            df['Month_Num'] = df['Month'].map(month_map)

            # Features: Month number
            X = df[['Month_Num']].values
            # Target: Total sales
            y = df['Total'].values

            return X, y, df

    def train_models(self):
        """Train multiple ML models and compare performance"""
        X, y, df = self.prepare_features()

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        }

        results = {}

        for name, model in models.items():
            # Train model
            model.fit(X_train_scaled, y_train)

            # Predictions
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)

            # Metrics
            mse = mean_squared_error(y_test, y_pred_test)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred_test)
            r2 = r2_score(y_test, y_pred_test)

            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')

            results[name] = {
                'model': model,
                'scaler': scaler,
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_test': y_test,
                'y_pred': y_pred_test
            }

            # Feature importance for tree-based models
            if hasattr(model, 'feature_importances_'):
                if self.is_cafe_level:
                    feature_names = [
                        'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Quarter',
                        'City_Encoded', 'Location_Encoded', 'Cafe_Encoded', 'Season_Encoded',
                        'Ticket Price', 'Quantity'
                    ]
                else:
                    feature_names = ['Month_Num']

                self.feature_importance[name] = dict(zip(feature_names, model.feature_importances_))

        self.models = results
        self.is_trained = True

        return results

    def predict_future(self, model_name='RandomForest', periods=3):
        """Predict future sales using the best model"""
        if not self.is_trained:
            self.train_models()

        if model_name not in self.models:
            model_name = list(self.models.keys())[0]

        model_info = self.models[model_name]
        model = model_info['model']
        scaler = model_info['scaler']

        predictions = {}

        if self.is_cafe_level:
            # For cafe-level data, predict for future months
            last_date = self.data['Sales Date'].max()
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                       periods=periods*30, freq='D')

            # Create future data template
            future_data = []
            for date in future_dates:
                # Sample from existing cafes (simplified prediction)
                sample_cafe = self.data.sample(1).iloc[0]

                future_record = {
                    'Month': date.month,
                    'Day': date.day,
                    'DayOfWeek': date.dayofweek,
                    'IsWeekend': int(date.dayofweek in [5, 6]),
                    'Quarter': date.quarter,
                    'City_Encoded': sample_cafe.get('City_Encoded', 0),
                    'Location_Encoded': sample_cafe.get('Location_Encoded', 0),
                    'Cafe_Encoded': sample_cafe.get('Cafe_Encoded', 0),
                    'Season_Encoded': 0,  # Would need proper encoding
                    'Ticket Price': sample_cafe['Ticket Price'],
                    'Quantity': sample_cafe['Quantity']
                }
                future_data.append(future_record)

            future_df = pd.DataFrame(future_data)
            X_future = future_df.values
            X_future_scaled = scaler.transform(X_future)
            pred_sales = model.predict(X_future_scaled)

            # Aggregate by month
            future_df['Predicted_Sales'] = pred_sales
            future_df['Date'] = future_dates
            monthly_preds = future_df.groupby(future_df['Date'].dt.strftime('%B'))['Predicted_Sales'].sum()

            predictions = monthly_preds.to_dict()

        else:
            # For monthly data, predict next months
            last_month = self.monthly_data['Month_Num'].max()

            for i in range(1, periods + 1):
                month_num = last_month + i
                X_pred = np.array([[month_num]])
                X_pred_scaled = scaler.transform(X_pred)
                pred = model.predict(X_pred_scaled)[0]
                month_name = self._month_num_to_name(month_num)
                predictions[month_name] = max(0, pred)

        return predictions

    def get_model_comparison(self):
        """Compare all trained models"""
        if not self.is_trained:
            self.train_models()

        comparison = {}
        for name, results in self.models.items():
            comparison[name] = {
                'RMSE': results['rmse'],
                'MAE': results['mae'],
                'R²': results['r2'],
                'CV_Mean': results['cv_mean'],
                'CV_Std': results['cv_std']
            }

        return comparison

    def get_best_model(self):
        """Get the best performing model based on R² score"""
        if not self.is_trained:
            self.train_models()

        best_model = max(self.models.items(), key=lambda x: x[1]['r2'])
        return best_model[0], best_model[1]

    def get_feature_importance(self, model_name=None):
        """Get feature importance for tree-based models"""
        if not self.is_trained:
            self.train_models()

        if model_name and model_name in self.feature_importance:
            return self.feature_importance[model_name]
        elif self.feature_importance:
            return self.feature_importance
        else:
            return {}

    def predict_with_confidence(self, model_name='RandomForest', periods=3, n_bootstraps=100):
        """Predict with confidence intervals using bootstrapping"""
        if not self.is_trained:
            self.train_models()

        predictions = []
        for _ in range(n_bootstraps):
            # Bootstrap sample
            bootstrap_data = self.data.sample(n=len(self.data), replace=True)
            temp_predictor = SalesPredictor(bootstrap_data)
            temp_predictor.train_models()
            pred = temp_predictor.predict_future(model_name, periods)
            predictions.append(pred)

        # Calculate confidence intervals
        pred_df = pd.DataFrame(predictions)
        confidence_intervals = {}

        for col in pred_df.columns:
            confidence_intervals[col] = {
                'mean': pred_df[col].mean(),
                'lower_95': pred_df[col].quantile(0.025),
                'upper_95': pred_df[col].quantile(0.975),
                'std': pred_df[col].std()
            }

        return confidence_intervals

    def _month_num_to_name(self, month_num):
        """Convert month number to name"""
        months = {
            1: 'January', 2: 'February', 3: 'March', 4: 'April', 5: 'May', 6: 'June',
            7: 'July', 8: 'August', 9: 'September', 10: 'October', 11: 'November', 12: 'December'
        }
        return months.get(month_num % 12, f'Month {month_num}')

if __name__ == "__main__":
    predictor = SalesPredictor(use_synthetic=True)
    results = predictor.train_models()

    print("Model Comparison:")
    comparison = predictor.get_model_comparison()
    for model_name, metrics in comparison.items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    best_model, _ = predictor.get_best_model()
    print(f"\nBest Model: {best_model}")

    future_preds = predictor.predict_future(best_model, 3)
    print(f"\nFuture Predictions ({best_model}):")
    for month, sales in future_preds.items():
        print(f"{month}: ₹{sales:,.0f}")

    # Feature importance
    importance = predictor.get_feature_importance(best_model)
    if importance:
        print(f"\nTop Features ({best_model}):")
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, imp in sorted_features[:5]:
            print(f"  {feature}: {imp:.4f}")
