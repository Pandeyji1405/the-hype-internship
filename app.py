import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from analyzer import SalesAnalyzer
from model import SalesPredictor
from data_loader import load_sales_data, aggregate_to_monthly
import base64
from io import BytesIO

# Set page configuration
st.set_page_config(
    page_title="The Hype Sales Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .sidebar-header {
        font-size: 1.25rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize data and analyzers
@st.cache_data
def load_data():
    df = load_sales_data(use_synthetic=True)
    monthly_df = aggregate_to_monthly(df)
    return df, monthly_df

@st.cache_resource
def initialize_analyzers():
    analyzer = SalesAnalyzer(use_synthetic=True)
    predictor = SalesPredictor(use_synthetic=True)
    predictor.train_models()
    return analyzer, predictor

# Load data and initialize analyzers
with st.spinner("Loading data and training models..."):
    df, monthly_df = load_data()
    analyzer, predictor = initialize_analyzers()

# Main header
st.markdown('<div class="main-header">📊 The Hype Art Events - Sales Performance Dashboard</div>', unsafe_allow_html=True)

# Sidebar for navigation and filters
st.sidebar.markdown('<div class="sidebar-header">🎛️ Navigation</div>', unsafe_allow_html=True)

# Navigation
page = st.sidebar.radio("Select View", [
    "📈 Overview Dashboard",
    "🏙️ City Analysis",
    "📍 Location Drill-down",
    "🏪 Cafe Performance",
    "🔮 Sales Forecasting",
    "🔍 Custom Queries",
    "📋 Data Export"
])

# Global filters
st.sidebar.markdown("---")
st.sidebar.markdown("**Global Filters**")

# Date range filter
date_range = st.sidebar.date_input(
    "Date Range",
    value=(df['Sales Date'].min(), df['Sales Date'].max()),
    min_value=df['Sales Date'].min(),
    max_value=df['Sales Date'].max()
)

# City filter
cities = ['All'] + sorted(df['City'].unique().tolist())
selected_city = st.sidebar.selectbox("City", cities, index=0)

# Apply filters
filtered_df = df.copy()
if selected_city != 'All':
    filtered_df = filtered_df[filtered_df['City'] == selected_city]

filtered_df = filtered_df[
    (filtered_df['Sales Date'] >= pd.to_datetime(date_range[0])) &
    (filtered_df['Sales Date'] <= pd.to_datetime(date_range[1]))
]

# Overview Dashboard
if page == "📈 Overview Dashboard":
    st.header("📈 Sales Overview")

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)

    summary = analyzer.get_summary_stats()

    with col1:
        st.metric("Total Sales", f"₹{summary['total_sales']:,.0f}")

    with col2:
        st.metric("Average Daily Sales", f"₹{summary['average_sales']:,.0f}")

    with col3:
        st.metric("Total Cafes", summary.get('total_cafes', 'N/A'))

    with col4:
        st.metric("Total Locations", summary.get('total_locations', 'N/A'))

    # Charts row 1
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monthly Sales Trend")
        monthly_sales = analyzer.get_monthly_totals()
        monthly_df_plot = pd.DataFrame(list(monthly_sales.items()), columns=['Month', 'Sales'])

        fig = px.line(monthly_df_plot, x='Month', y='Sales',
                     title="Monthly Sales Trend",
                     markers=True)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("City-wise Sales Distribution")
        city_totals = analyzer.get_city_totals()
        city_df = pd.DataFrame(list(city_totals.items()), columns=['City', 'Sales'])

        fig = px.pie(city_df, values='Sales', names='City',
                    title="Sales Distribution by City")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Charts row 2
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top Performing Cafes")
        top_cafes = analyzer.get_top_cafes(10)
        if top_cafes:
            cafes_df = pd.DataFrame(list(top_cafes.items()), columns=['Cafe', 'Sales'])
            fig = px.bar(cafes_df.head(10), x='Sales', y='Cafe', orientation='h',
                        title="Top 10 Cafes by Sales")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Sales by Ticket Price Range")
        price_ranges = pd.cut(filtered_df['Ticket Price'],
                             bins=[0, 200, 300, 400, 500, 1000],
                             labels=['<₹200', '₹200-300', '₹300-400', '₹400-500', '>₹500'])
        price_sales = filtered_df.groupby(price_ranges)['Sales Amount'].sum()

        fig = px.bar(x=price_sales.index, y=price_sales.values,
                    title="Sales by Ticket Price Range")
        fig.update_layout(height=400, xaxis_title="Price Range", yaxis_title="Sales (₹)")
        st.plotly_chart(fig, use_container_width=True)

# City Analysis
elif page == "🏙️ City Analysis":
    st.header("🏙️ City-wise Analysis")

    cities_list = sorted(df['City'].unique())
    selected_city_analysis = st.selectbox("Select City for Detailed Analysis", cities_list)

    city_data = df[df['City'] == selected_city_analysis]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(f"{selected_city_analysis} Total Sales", f"₹{city_data['Sales Amount'].sum():,.0f}")

    with col2:
        st.metric(f"{selected_city_analysis} Average Sale", f"₹{city_data['Sales Amount'].mean():,.0f}")

    with col3:
        st.metric(f"{selected_city_analysis} Total Cafes", len(city_data.groupby(['Cafe Location', 'Cafe Name'])))

    # City heatmap
    st.subheader(f"Location Performance Heatmap - {selected_city_analysis}")
    heatmap_data = analyzer.get_heatmap_data()
    if selected_city_analysis in heatmap_data.columns:
        city_heatmap = heatmap_data[[selected_city_analysis]].reset_index()
        city_heatmap = city_heatmap[city_heatmap[selected_city_analysis] > 0]

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(city_heatmap.set_index('Cafe Location').T, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
        plt.title(f"Sales by Location in {selected_city_analysis}")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    # Monthly trend for city
    st.subheader(f"Monthly Sales Trend - {selected_city_analysis}")
    city_monthly = city_data.groupby(city_data['Sales Date'].dt.strftime('%B'))['Sales Amount'].sum()
    city_monthly_df = pd.DataFrame({'Month': city_monthly.index, 'Sales': city_monthly.values})

    fig = px.bar(city_monthly_df, x='Month', y='Sales',
                title=f"Monthly Sales in {selected_city_analysis}")
    st.plotly_chart(fig, use_container_width=True)

# Location Drill-down
elif page == "📍 Location Drill-down":
    st.header("📍 Location-wise Analysis")

    if selected_city != 'All':
        locations = sorted(df[df['City'] == selected_city]['Cafe Location'].unique())
    else:
        locations = sorted(df['Cafe Location'].unique())

    selected_location = st.selectbox("Select Location", locations)

    location_data = df[df['Cafe Location'] == selected_location]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(f"{selected_location} Total Sales", f"₹{location_data['Sales Amount'].sum():,.0f}")

    with col2:
        st.metric(f"{selected_location} Average Sale", f"₹{location_data['Sales Amount'].mean():,.0f}")

    with col3:
        st.metric(f"{selected_location} Total Cafes", len(location_data['Cafe Name'].unique()))

    # Cafes in location
    st.subheader(f"Cafe Performance in {selected_location}")
    location_cafes = location_data.groupby('Cafe Name')['Sales Amount'].sum().sort_values(ascending=False)

    fig = px.bar(x=location_cafes.index, y=location_cafes.values,
                title=f"Cafe Sales in {selected_location}")
    fig.update_layout(xaxis_title="Cafe", yaxis_title="Sales (₹)")
    st.plotly_chart(fig, use_container_width=True)

    # Daily sales trend for location
    st.subheader(f"Daily Sales Trend - {selected_location}")
    daily_sales = location_data.groupby('Sales Date')['Sales Amount'].sum().reset_index()

    fig = px.line(daily_sales, x='Sales Date', y='Sales Amount',
                 title=f"Daily Sales in {selected_location}")
    st.plotly_chart(fig, use_container_width=True)

# Cafe Performance
elif page == "🏪 Cafe Performance":
    st.header("🏪 Individual Cafe Analysis")

    # Cafe selector
    cafes = df.groupby(['City', 'Cafe Location', 'Cafe Name']).size().reset_index()
    cafe_options = [f"{row['Cafe Name']} ({row['City']} - {row['Cafe Location']})" for _, row in cafes.iterrows()]
    selected_cafe_option = st.selectbox("Select Cafe", cafe_options)

    # Parse selection
    cafe_name = selected_cafe_option.split(' (')[0]
    city_loc = selected_cafe_option.split(' (')[1].rstrip(')')
    city, location = city_loc.split(' - ')

    cafe_data = df[(df['Cafe Name'] == cafe_name) &
                   (df['City'] == city) &
                   (df['Cafe Location'] == location)]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(f"{cafe_name} Total Sales", f"₹{cafe_data['Sales Amount'].sum():,.0f}")

    with col2:
        st.metric("Average Daily Sales", f"₹{cafe_data['Sales Amount'].mean():,.0f}")

    with col3:
        st.metric("Total Tickets Sold", cafe_data['Quantity'].sum())

    with col4:
        st.metric("Average Ticket Price", f"₹{cafe_data['Ticket Price'].mean():.0f}")

    # Daily sales chart
    st.subheader(f"Daily Sales Performance - {cafe_name}")
    daily_cafe_sales = cafe_data.groupby('Sales Date')['Sales Amount'].sum().reset_index()

    fig = px.bar(daily_cafe_sales, x='Sales Date', y='Sales Amount',
                title=f"Daily Sales for {cafe_name}")
    st.plotly_chart(fig, use_container_width=True)

    # Ticket price distribution
    st.subheader(f"Ticket Price Distribution - {cafe_name}")
    fig = px.histogram(cafe_data, x='Ticket Price', nbins=20,
                      title=f"Ticket Price Distribution for {cafe_name}")
    st.plotly_chart(fig, use_container_width=True)

# Sales Forecasting
elif page == "🔮 Sales Forecasting":
    st.header("🔮 Sales Forecasting")

    # Model comparison
    st.subheader("Model Performance Comparison")
    comparison = predictor.get_model_comparison()
    comp_df = pd.DataFrame(comparison).T

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(comp_df, x=comp_df.index, y='R²',
                    title="Model R² Scores", color=comp_df.index)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(comp_df, x=comp_df.index, y='MAE',
                    title="Model Mean Absolute Error", color=comp_df.index)
        st.plotly_chart(fig, use_container_width=True)

    # Future predictions
    st.subheader("Future Sales Predictions")

    model_choice = st.selectbox("Select Model for Prediction", list(comparison.keys()))
    periods = st.slider("Prediction Periods", 1, 12, 3)

    predictions = predictor.predict_future(model_choice, periods)

    pred_df = pd.DataFrame(list(predictions.items()), columns=['Month', 'Predicted Sales'])

    fig = px.bar(pred_df, x='Month', y='Predicted Sales',
                title=f"Sales Predictions using {model_choice}")
    fig.update_layout(yaxis_title="Predicted Sales (₹)")
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.subheader("Feature Importance")
    importance = predictor.get_feature_importance(model_choice)
    if importance:
        imp_df = pd.DataFrame(list(importance.items()), columns=['Feature', 'Importance'])
        imp_df = imp_df.sort_values('Importance', ascending=True)

        fig = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                    title=f"Feature Importance ({model_choice})")
        st.plotly_chart(fig, use_container_width=True)

# Custom Queries
elif page == "🔍 Custom Queries":
    st.header("🔍 Custom Business Queries")

    st.markdown("Build custom queries to analyze specific aspects of your sales data.")

    # Query builder
    col1, col2 = st.columns(2)

    with col1:
        query_city = st.selectbox("City", ['All'] + sorted(df['City'].unique().tolist()))
        query_location = st.selectbox("Location", ['All'] + sorted(df['Cafe Location'].unique().tolist()))
        query_cafe = st.selectbox("Cafe", ['All'] + sorted(df['Cafe Name'].unique().tolist()))

    with col2:
        min_sales = st.number_input("Min Sales Amount", 0, int(df['Sales Amount'].max()))
        max_sales = st.number_input("Max Sales Amount", min_sales, int(df['Sales Amount'].max()), int(df['Sales Amount'].max()))
        min_date = st.date_input("From Date", df['Sales Date'].min())
        max_date = st.date_input("To Date", df['Sales Date'].max())

    # Build query filters
    filters = {}
    if query_city != 'All':
        filters['city'] = query_city
    if query_location != 'All':
        filters['location'] = query_location
    if query_cafe != 'All':
        filters['cafe'] = query_cafe
    if min_sales > 0:
        filters['min_amount'] = min_sales
    if max_sales < df['Sales Amount'].max():
        filters['max_amount'] = max_sales
    filters['date_from'] = min_date
    filters['date_to'] = max_date

    # Execute query
    if st.button("Run Query"):
        results = analyzer.custom_query(filters)

        st.success(f"Found {len(results)} matching records")

        if not results.empty:
            # Summary stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Sales", f"₹{results['Sales Amount'].sum():,.0f}")
            with col2:
                st.metric("Average Sale", f"₹{results['Sales Amount'].mean():,.0f}")
            with col3:
                st.metric("Total Records", len(results))

            # Results table
            st.subheader("Query Results")
            st.dataframe(results.head(100))

            # Visualization
            st.subheader("Sales by Date")
            daily_results = results.groupby('Sales Date')['Sales Amount'].sum().reset_index()
            fig = px.line(daily_results, x='Sales Date', y='Sales Amount')
            st.plotly_chart(fig, use_container_width=True)

# Data Export
elif page == "📋 Data Export":
    st.header("📋 Data Export")

    st.markdown("Export your sales data in various formats for further analysis.")

    export_format = st.selectbox("Export Format", ["CSV", "Excel"])

    # Data selection
    export_data = st.radio("Data to Export",
                          ["Filtered Data", "Full Dataset", "Monthly Aggregated"])

    if export_data == "Filtered Data":
        export_df = filtered_df
    elif export_data == "Full Dataset":
        export_df = df
    else:
        export_df = monthly_df

    # Preview
    st.subheader("Data Preview")
    st.dataframe(export_df.head())

    # Export button
    if st.button("Generate Export File"):
        if export_format == "CSV":
            csv = export_df.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="sales_data.csv">Download CSV File</a>'
            st.markdown(href, unsafe_allow_html=True)
        else:
            # For Excel export, we'd need openpyxl
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                export_df.to_excel(writer, sheet_name='Sales Data', index=False)
            buffer.seek(0)
            b64 = base64.b64encode(buffer.getvalue()).decode()
            href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="sales_data.xlsx">Download Excel File</a>'
            st.markdown(href, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("**The Hype Art Events Sales Analyzer** - Powered by Streamlit, Machine Learning, and Advanced Analytics")

if __name__ == "__main__":
    st.write("Run this app with: `streamlit run app.py`")
