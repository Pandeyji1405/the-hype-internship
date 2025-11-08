import pandas as pd
import numpy as np
from data_loader import load_sales_data, aggregate_to_monthly
import seaborn as sns
import matplotlib.pyplot as plt

class SalesAnalyzer:
    def __init__(self, data=None, use_synthetic=True):
        if data is None:
            self.data = load_sales_data(use_synthetic=use_synthetic)
        else:
            self.data = data

        # Determine if data is cafe-level or aggregated
        self.is_cafe_level = 'Cafe Name' in self.data.columns

        if self.is_cafe_level:
            self.monthly_data = aggregate_to_monthly(self.data)
        else:
            self.monthly_data = self.data

    def get_total_sales(self):
        """Get total sales across all cities and periods"""
        if self.is_cafe_level:
            return self.data['Sales Amount'].sum()
        else:
            return self.monthly_data['Total'].sum()

    def get_city_totals(self):
        """Get total sales by city"""
        if self.is_cafe_level:
            return self.data.groupby('City')['Sales Amount'].sum().to_dict()
        else:
            cities = ['Pune', 'Mumbai', 'Bangalore']
            return {city: self.monthly_data[city].sum() for city in cities}

    def get_location_totals(self):
        """Get total sales by location within cities"""
        if not self.is_cafe_level:
            return {}
        return self.data.groupby(['City', 'Cafe Location'])['Sales Amount'].sum().to_dict()

    def get_cafe_totals(self):
        """Get total sales by individual cafe"""
        if not self.is_cafe_level:
            return {}
        return self.data.groupby(['City', 'Cafe Location', 'Cafe Name'])['Sales Amount'].sum().to_dict()

    def get_monthly_totals(self):
        """Get total sales by month"""
        if self.is_cafe_level:
            monthly = self.data.copy()
            monthly['Month'] = monthly['Sales Date'].dt.strftime('%B')
            monthly['Year'] = monthly['Sales Date'].dt.year
            return monthly.groupby(['Year', 'Month'])['Sales Amount'].sum().to_dict()
        else:
            return self.monthly_data.set_index('Month')['Total'].to_dict()

    def get_average_sales(self):
        """Get average sales"""
        if self.is_cafe_level:
            return self.data['Sales Amount'].mean()
        else:
            return self.monthly_data['Total'].mean()

    def get_city_averages(self):
        """Get average sales by city"""
        if self.is_cafe_level:
            return self.data.groupby('City')['Sales Amount'].mean().to_dict()
        else:
            cities = ['Pune', 'Mumbai', 'Bangalore']
            return {city: self.monthly_data[city].mean() for city in cities}

    def get_sales_trend(self):
        """Get sales trend (percentage change month over month)"""
        monthly_totals = pd.Series(self.get_monthly_totals())
        pct_change = monthly_totals.pct_change() * 100
        return pct_change.to_dict()

    def get_top_performing_month(self):
        """Get the month with highest sales"""
        monthly_totals = self.get_monthly_totals()
        top_month = max(monthly_totals, key=monthly_totals.get)
        return {
            'month': top_month,
            'total': monthly_totals[top_month]
        }

    def get_top_cafes(self, n=10):
        """Get top performing cafes by sales"""
        if not self.is_cafe_level:
            return {}
        cafe_totals = self.get_cafe_totals()
        sorted_cafes = sorted(cafe_totals.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_cafes[:n])

    def get_top_locations(self, n=10):
        """Get top performing locations by sales"""
        if not self.is_cafe_level:
            return {}
        location_totals = self.get_location_totals()
        sorted_locations = sorted(location_totals.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_locations[:n])

    def get_seasonal_analysis(self):
        """Analyze seasonal patterns"""
        if not self.is_cafe_level:
            return {}

        seasonal_data = self.data.copy()
        seasonal_data['Month'] = seasonal_data['Sales Date'].dt.month
        seasonal_data['Season'] = seasonal_data['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Monsoon', 10: 'Monsoon', 11: 'Monsoon'
        })

        return seasonal_data.groupby('Season')['Sales Amount'].agg(['sum', 'mean', 'count']).to_dict()

    def get_heatmap_data(self):
        """Prepare data for location-city heatmap"""
        if not self.is_cafe_level:
            return pd.DataFrame()

        heatmap_data = self.data.pivot_table(
            index='Cafe Location',
            columns='City',
            values='Sales Amount',
            aggfunc='sum',
            fill_value=0
        )
        return heatmap_data

    def get_trend_analysis(self):
        """Get detailed trend analysis with moving averages"""
        if not self.is_cafe_level:
            return {}

        daily_sales = self.data.groupby('Sales Date')['Sales Amount'].sum().reset_index()
        daily_sales = daily_sales.sort_values('Sales Date')

        # Calculate moving averages
        daily_sales['MA7'] = daily_sales['Sales Amount'].rolling(window=7).mean()
        daily_sales['MA30'] = daily_sales['Sales Amount'].rolling(window=30).mean()

        return {
            'daily_sales': daily_sales.set_index('Sales Date')['Sales Amount'].to_dict(),
            'ma7': daily_sales.set_index('Sales Date')['MA7'].to_dict(),
            'ma30': daily_sales.set_index('Sales Date')['MA30'].to_dict()
        }

    def custom_query(self, filters=None):
        """Execute custom queries on the data"""
        if filters is None:
            filters = {}

        df = self.data.copy()

        if 'city' in filters:
            df = df[df['City'] == filters['city']]
        if 'location' in filters:
            df = df[df['Cafe Location'] == filters['location']]
        if 'cafe' in filters:
            df = df[df['Cafe Name'] == filters['cafe']]
        if 'date_from' in filters:
            df = df[df['Sales Date'] >= filters['date_from']]
        if 'date_to' in filters:
            df = df[df['Sales Date'] <= filters['date_to']]
        if 'min_amount' in filters:
            df = df[df['Sales Amount'] >= filters['min_amount']]
        if 'max_amount' in filters:
            df = df[df['Sales Amount'] <= filters['max_amount']]

        return df

    def get_summary_stats(self):
        """Get comprehensive summary statistics"""
        summary = {
            'total_sales': self.get_total_sales(),
            'average_sales': self.get_average_sales(),
            'city_totals': self.get_city_totals(),
            'city_averages': self.get_city_averages(),
            'monthly_totals': self.get_monthly_totals(),
            'top_month': self.get_top_performing_month(),
            'sales_trend': self.get_sales_trend(),
            'is_cafe_level': self.is_cafe_level
        }

        if self.is_cafe_level:
            summary.update({
                'location_totals': self.get_location_totals(),
                'cafe_totals': self.get_cafe_totals(),
                'top_cafes': self.get_top_cafes(5),
                'top_locations': self.get_top_locations(5),
                'seasonal_analysis': self.get_seasonal_analysis(),
                'trend_analysis': self.get_trend_analysis(),
                'total_cafes': len(self.data.groupby(['City', 'Cafe Location', 'Cafe Name'])),
                'total_locations': len(self.data.groupby(['City', 'Cafe Location']))
            })

        return summary

if __name__ == "__main__":
    analyzer = SalesAnalyzer(use_synthetic=True)
    summary = analyzer.get_summary_stats()
    print("Enhanced Sales Analysis Summary:")
    print(f"Data Level: {'Cafe-level' if summary['is_cafe_level'] else 'Aggregated'}")
    print(f"Total Sales: ₹{summary['total_sales']:,.0f}")
    print(f"Average Sales: ₹{summary['average_sales']:,.0f}")
    print(f"Cities: {list(summary['city_totals'].keys())}")

    if summary['is_cafe_level']:
        print(f"Total Cafes: {summary['total_cafes']}")
        print(f"Total Locations: {summary['total_locations']}")
        print(f"Top Cafe: {list(summary['top_cafes'].keys())[0]}")
        print(f"Seasonal Analysis: {summary['seasonal_analysis']}")
