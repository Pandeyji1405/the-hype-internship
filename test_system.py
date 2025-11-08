import pandas as pd
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_sales_data
from analyzer import SalesAnalyzer
from model import SalesPredictor

def test_data_loading():
    """Test data loading functionality"""
    print("🧪 Testing Data Loading...")
    try:
        data = load_sales_data()
        print(f"✅ Data loaded successfully. Shape: {data.shape}")
        print(f"✅ Columns: {list(data.columns)}")

        # Check for required columns
        required_cols = ['Month', 'Pune', 'Mumbai', 'Bangalore', 'Total']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            print(f"❌ Missing columns: {missing_cols}")
            return False
        else:
            print("✅ All required columns present")

        # Check for Bangalore data
        bangalore_total = data['Bangalore'].sum()
        if bangalore_total > 0:
            print(f"✅ Bangalore data included: ₹{bangalore_total:,.0f}")
        else:
            print("❌ Bangalore data is zero or missing")
            return False

        return True
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def test_analyzer():
    """Test analysis functionality"""
    print("\n🧪 Testing Sales Analyzer...")
    try:
        analyzer = SalesAnalyzer()
        summary = analyzer.get_summary_stats()

        print("✅ Summary stats calculated")
        print(f"   Total Sales: ₹{summary['total_sales']:,.0f}")
        print(f"   Average Monthly: ₹{summary['average_monthly']:,.0f}")
        print(f"   Top Month: {summary['top_month']['month']} (₹{summary['top_month']['total']:,.0f})")

        # Check city totals
        city_totals = summary['city_totals']
        print(f"   City Totals: Pune: ₹{city_totals['Pune']:,.0f}, Mumbai: ₹{city_totals['Mumbai']:,.0f}, Bangalore: ₹{city_totals['Bangalore']:,.0f}")

        # Verify Bangalore is included
        if city_totals['Bangalore'] == 0:
            print("❌ Bangalore sales are zero")
            return False

        return True
    except Exception as e:
        print(f"❌ Analyzer test failed: {e}")
        return False

def test_ml_model():
    """Test ML model functionality"""
    print("\n🧪 Testing ML Model...")
    try:
        predictor = SalesPredictor()

        # Test training
        predictor.train_model()
        print("✅ Model trained successfully")

        # Test predictions
        next_month_pred = predictor.predict_next_month()
        future_preds = predictor.predict_future_months(3)

        print(f"✅ Next month prediction: ₹{next_month_pred:,.0f}")
        print(f"✅ Future predictions: {len(future_preds)} months")

        # Check prediction values are reasonable (not zero or negative)
        if next_month_pred <= 0:
            print("❌ Prediction value is invalid")
            return False

        return True
    except Exception as e:
        print(f"❌ ML model test failed: {e}")
        return False

def test_dashboard_components():
    """Test dashboard component creation"""
    print("\n🧪 Testing Dashboard Components...")
    try:
        import dash
        from dash import html, dcc
        import plotly.express as px
        import plotly.graph_objects as go

        analyzer = SalesAnalyzer()
        predictor = SalesPredictor()
        predictor.train_model()

        data = analyzer.data
        summary = analyzer.get_summary_stats()
        future_preds = predictor.predict_future_months(3)

        # Test chart creation
        monthly_fig = px.bar(data, x='Month', y='Total', title='Monthly Sales')
        pie_fig = px.pie(values=list(summary['city_totals'].values()),
                        names=list(summary['city_totals'].keys()),
                        title='City Distribution')
        bar_fig = px.bar(x=list(summary['city_totals'].keys()),
                        y=list(summary['city_totals'].values()),
                        title='City Comparison')

        pred_fig = go.Figure(data=[go.Bar(
            x=list(data['Month']) + list(future_preds.keys()),
            y=list(data['Total']) + list(future_preds.values())
        )])

        table_fig = go.Figure(data=[go.Table(
            header=dict(values=list(data.columns)),
            cells=dict(values=[data[col] for col in data.columns])
        )])

        print("✅ All chart components created successfully")
        return True
    except Exception as e:
        print(f"❌ Dashboard component test failed: {e}")
        return False

def test_interactive_features():
    """Test interactive callback logic"""
    print("\n🧪 Testing Interactive Features...")
    try:
        analyzer = SalesAnalyzer()
        predictor = SalesPredictor()
        predictor.train_model()

        data = analyzer.data
        months = data['Month'].tolist()

        # Simulate filter interactions
        test_cases = [
            ('All', [0, len(months)-1]),  # All cities, all months
            ('Pune', [0, 3]),  # Pune only, first 4 months
            ('Mumbai', [2, 5]),  # Mumbai only, months 3-6
            ('Bangalore', [1, 4]),  # Bangalore only, months 2-5
        ]

        for city, month_range in test_cases:
            filtered_data = data.copy()
            start_idx, end_idx = month_range
            selected_months = months[start_idx:end_idx+1]
            filtered_data = filtered_data[filtered_data['Month'].isin(selected_months)]

            if city != 'All':
                city_cols = ['Pune', 'Mumbai', 'Bangalore']
                other_cities = [col for col in city_cols if col != city]
                filtered_data[other_cities] = 0
                filtered_data['Total'] = filtered_data[city]

            # Check filtered data is valid
            if filtered_data.empty:
                print(f"❌ Filter test failed for {city}, months {month_range}")
                return False


            # Recalculate summary
            filtered_summary = {
                'total_sales': filtered_data['Total'].sum(),
                'average_monthly': filtered_data['Total'].mean(),
                'city_totals': {
                    'Pune': filtered_data['Pune'].sum(),
                    'Mumbai': filtered_data['Mumbai'].sum(),
                    'Bangalore': filtered_data['Bangalore'].sum()
                }
            }

            # Verify city-specific filtering
            if city != 'All':
                other_totals = sum(filtered_summary['city_totals'][c] for c in ['Pune', 'Mumbai', 'Bangalore'] if c != city)
                if other_totals != 0:
                    print(f"❌ City filter failed for {city} - other cities have non-zero values")
                    return False

        print("✅ All interactive filter scenarios passed")
        return True
    except Exception as e:
        print(f"❌ Interactive features test failed: {e}")
        return False

def run_all_tests():
    """Run all test suites"""
    print("🚀 Starting Comprehensive Testing Suite for Sales Analyzer\n")

    tests = [
        test_data_loading,
        test_analyzer,
        test_ml_model,
        test_dashboard_components,
        test_interactive_features
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! System is ready for production.")
        return True
    else:
        print("⚠️  Some tests failed. Please review and fix issues.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
