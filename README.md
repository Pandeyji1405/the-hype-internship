# 🎨 The Hype Art Events - Sales Performance Analyzer

A comprehensive sales analysis dashboard for The Hype Art Events cafe chain, featuring advanced analytics, machine learning predictions, and interactive visualizations.

## 📋 Table of Contents

- [Features](#features)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Data Structure](#data-structure)
- [Screenshots](#screenshots)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

## ✨ Features

### 📊 Multi-Level Analysis
- **City-level analysis**: Compare performance across Pune, Mumbai, and Bangalore
- **Location-level drill-down**: Analyze performance by specific areas within cities
- **Cafe-level insights**: Detailed performance metrics for individual cafes

### 🤖 Advanced Machine Learning
- **Multiple ML models**: RandomForest and XGBoost regression models
- **Model comparison**: Automated comparison of model performance
- **Sales forecasting**: Predict future sales with confidence intervals
- **Feature importance**: Understand what drives sales performance

### 📈 Interactive Visualizations
- **Heatmaps**: Location-city performance matrices
- **Trend analysis**: Sales trends with moving averages
- **Leaderboards**: Top performing cafes and locations
- **Custom charts**: Interactive Plotly visualizations

### 🔍 Custom Business Queries
- **Flexible filtering**: Filter by city, location, date range, sales amount
- **Ad-hoc analysis**: Create custom queries for specific business questions
- **Real-time results**: Instant query execution and visualization

### 📤 Data Export
- **Multiple formats**: Export data as CSV, Excel, or JSON
- **Summary reports**: Generate comprehensive business reports
- **Filtered exports**: Export only the data you need

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost
- **Visualization**: Plotly, Seaborn, Matplotlib
- **Data Storage**: Excel/CSV files

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd sales_analyzer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** and navigate to `http://localhost:8501`

## 📖 Usage

### Getting Started
1. Launch the Streamlit app using the command above
2. Use the sidebar to navigate between different analysis sections
3. Apply global filters (cities, date ranges) to focus your analysis

### Navigation Guide

#### 📊 Overview Dashboard
- View key performance metrics and high-level insights
- See sales distribution across cities and monthly trends
- Access top performers at a glance

#### 🏙️ City Analysis
- Select a specific city for detailed analysis
- View location and cafe performance within the selected city
- Compare different areas and venues

#### 📍 Location Analysis
- Explore performance by geographical locations
- View heatmaps showing location-city performance
- Identify high-performing areas

#### 🏪 Cafe Performance
- See detailed rankings of individual cafes
- Analyze performance metrics for each venue
- Identify top and underperforming locations

#### 🔮 Predictions & Forecasting
- View ML model performance comparisons
- Generate sales forecasts for future periods
- Understand feature importance and drivers

#### 🔍 Custom Queries
- Build custom queries with flexible filters
- Perform ad-hoc analysis for specific business questions
- Export query results for further analysis

#### 📤 Data Export
- Export data in multiple formats (CSV, Excel, JSON)
- Generate summary reports
- Download filtered datasets

## 📊 Data Structure

The application uses detailed cafe-level sales data with the following structure:

| Column | Description | Type |
|--------|-------------|------|
| City | City name (Pune, Mumbai, Bangalore) | String |
| Cafe Location | Specific location/area within city | String |
| Cafe Name | Name of the individual cafe | String |
| Sales Date | Date of the sales transaction | DateTime |
| Ticket Price | Price per ticket | Integer |
| Quantity | Number of tickets sold | Integer |
| Sales Amount | Total sales amount (calculated) | Integer |

### Sample Data
```
City,Cafe Location,Cafe Name,Sales Date,Ticket Price,Quantity,Sales Amount
Pune,FC Road,Artisan Brew,2025-01-15,250,15,3750
Mumbai,Bandra,Creative Corner,2025-01-16,300,12,3600
Bangalore,Koramangala,Palette Place,2025-01-17,200,20,4000
```

## 📸 Screenshots

### Overview Dashboard
![Overview Dashboard](screenshots/overview_dashboard.png)
*Main dashboard showing key metrics and city-wise performance*

### City Analysis
![City Analysis](screenshots/city_analysis.png)
*Detailed analysis for selected cities with location and cafe breakdowns*

### ML Predictions
![Predictions](screenshots/predictions.png)
*Machine learning predictions and model performance comparison*

### Custom Queries
![Custom Queries](screenshots/custom_queries.png)
*Flexible query builder for ad-hoc business analysis*

## 📁 Project Structure

```
sales_analyzer/
│
├── app.py                 # Main Streamlit application
├── data_loader.py         # Data loading and synthetic data generation
├── analyzer.py            # Business logic and analysis functions
├── model.py               # Machine learning models and predictions
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── TODO.md                # Development tasks and progress
│
├── screenshots/           # Application screenshots
│   ├── overview_dashboard.png
│   ├── city_analysis.png
│   ├── predictions.png
│   └── custom_queries.png
│
└── data/                  # Data files (if any)
    └── sales_data.xlsx    # Original sales data (optional)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Write tests for new features
- Update documentation for significant changes

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

For questions or support, please contact the development team or create an issue in the repository.

---

**Built with ❤️ for The Hype Art Events**
