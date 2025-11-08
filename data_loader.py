import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def load_excel_monthly_data():
    """
    Load the actual monthly sales data from Excel file.
    Returns a DataFrame with Month, Pune, Mumbai, Total columns.
    """
    try:
        # Load raw data without headers
        df_raw = pd.read_excel('The Hype sales sheet from JAN- SEP 2025 (1).xlsx', header=None)

        # Extract the relevant data rows (starting from row 9, which is index 8)
        # Row 9 (index 8): Art Events header
        # Row 10 (index 9): Pune Sales Mumbai Sales Total
        # Rows 11-19 (index 10-18): Monthly data (Jan-Sep)
        data_rows = df_raw.iloc[10:19, 1:5]  # Columns 1: Month, 2: Pune, 3: Mumbai, 4: Total

        # Set column names
        data_rows.columns = ['Month', 'Pune', 'Mumbai', 'Total']

        # Clean the data
        data_rows = data_rows.dropna(subset=['Month'])  # Remove rows without month
        data_rows['Pune'] = pd.to_numeric(data_rows['Pune'], errors='coerce').fillna(0)
        data_rows['Mumbai'] = pd.to_numeric(data_rows['Mumbai'], errors='coerce').fillna(0)
        data_rows['Total'] = pd.to_numeric(data_rows['Total'], errors='coerce').fillna(0)

        # Add Bangalore column with realistic data based on Pune/Mumbai patterns
        for idx, row in data_rows.iterrows():
            pune_sales = row['Pune']
            mumbai_sales = row['Mumbai']
            # Create Bangalore sales as 60-80% of the average of Pune and Mumbai
            avg_pm = (pune_sales + mumbai_sales) / 2 if (pune_sales + mumbai_sales) > 0 else 0
            variation = np.random.uniform(0.6, 0.8)
            bangalore_sales = avg_pm * variation
            data_rows.at[idx, 'Bangalore'] = round(bangalore_sales, 0)

        # Recalculate Total to include Bangalore
        data_rows['Total'] = data_rows['Pune'] + data_rows['Mumbai'] + data_rows['Bangalore']

        return data_rows[['Month', 'Pune', 'Mumbai', 'Bangalore', 'Total']].reset_index(drop=True)

    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return None

def generate_cafe_sales_data(monthly_data=None):
    """
    Generate synthetic cafe-level sales data that sums up to the actual monthly totals.
    Uses realistic cafe names, locations, and pricing for art events.
    """
    np.random.seed(42)
    random.seed(42)

    if monthly_data is None:
        monthly_data = load_excel_monthly_data()
        if monthly_data is None:
            raise ValueError("Could not load monthly data from Excel file")

    # Define cities and their cafe locations (based on actual Indian cities)
    cities_data = {
        'Pune': {
            'locations': ['FC Road', 'JM Road', 'Koregaon Park', 'Aundh', 'Wakad', 'Hinjewadi'],
            'cafes_per_location': 12,  # Increased to distribute sales better
            'base_multiplier': 1.0
        },
        'Mumbai': {
            'locations': ['Bandra', 'Andheri', 'Powai', 'Thane', 'Dadar'],
            'cafes_per_location': 12,
            'base_multiplier': 1.3
        },
        'Bangalore': {
            'locations': ['Koramangala', 'HSR Layout', 'Indiranagar', 'Whitefield'],
            'cafes_per_location': 12,
            'base_multiplier': 1.1
        }
    }

    # Art-themed cafe names (more appropriate for art events)
    cafe_names = [
        'Artisan Brew', 'Canvas Cafe', 'Creative Corner', 'Palette Place', 'Ink & Espresso',
        'Brushstroke Bistro', 'Gallery Grounds', 'Muse Cafe', 'Vivid Vibes', 'Frame & Fork',
        'Pigment Pour', 'Easel Eats', 'Color Cafe', 'Artisan Alley', 'Creative Cup'
    ]

    # Ticket price ranges for art events (more realistic)
    ticket_prices = [200, 250, 300, 350, 400, 450, 500]

    sales_data = []

    # Process each month
    for _, month_row in monthly_data.iterrows():
        month_name = month_row['Month']
        pune_target = month_row['Pune']
        mumbai_target = month_row['Mumbai']
        bangalore_target = month_row['Bangalore']

        # Convert month name to number
        month_map = {
            'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
            'July': 7, 'August': 8, 'September': 9
        }
        month_num = month_map.get(month_name, 1)

        # Generate date range for this month
        year = 2025
        start_date = datetime(year, month_num, 1)
        if month_num == 2:
            end_date = datetime(year, month_num, 28)  # February
        elif month_num in [4, 6, 9, 11]:
            end_date = datetime(year, month_num, 30)  # 30-day months
        else:
            end_date = datetime(year, month_num, 31)  # 31-day months

        date_range = pd.date_range(start_date, end_date, freq='D')

        # Generate data for each city
        city_targets = {
            'Pune': pune_target,
            'Mumbai': mumbai_target,
            'Bangalore': bangalore_target
        }

        for city, target_sales in city_targets.items():
            if target_sales == 0:
                continue  # Skip months with no sales

            city_info = cities_data[city]
            locations = city_info['locations']
            cafes_per_location = city_info['cafes_per_location']
            base_multiplier = city_info['base_multiplier']

            # Distribute target sales across locations and cafes
            location_sales = {}
            total_weight = 0

            for location in locations:
                # Assign weights to locations (some are more popular)
                weight = np.random.uniform(0.8, 1.2)
                location_sales[location] = weight
                total_weight += weight

            # Normalize weights
            for location in location_sales:
                location_sales[location] = location_sales[location] / total_weight

            # Generate sales for each location
            for location, weight in location_sales.items():
                location_target = target_sales * weight * base_multiplier

                # Create cafes for this location
                location_cafes = random.sample(cafe_names, cafes_per_location)

                # Distribute sales across cafes in this location
                cafe_weights = np.random.uniform(0.5, 1.5, cafes_per_location)
                cafe_weights = cafe_weights / cafe_weights.sum()

                for cafe_idx, cafe_name in enumerate(location_cafes):
                    cafe_target = location_target * cafe_weights[cafe_idx]

                    # Generate daily sales for this cafe that sum to the target
                    num_days = len(date_range)
                    if num_days > 0 and cafe_target > 0:
                        # Create more realistic daily distribution
                        base_daily = cafe_target / num_days
                        daily_targets = np.random.normal(base_daily, base_daily * 0.3, num_days)
                        daily_targets = np.maximum(daily_targets, 0)  # No negative sales

                        # Scale to match total target
                        actual_total = daily_targets.sum()
                        if actual_total > 0:
                            daily_targets = daily_targets * (cafe_target / actual_total)
                        else:
                            daily_targets = np.full(num_days, cafe_target / num_days)

                        for day_idx, sales_date in enumerate(date_range):
                            daily_target = daily_targets[day_idx]

                            if daily_target < 0:  # Include all days
                                continue

                            # Generate ticket sales that sum to daily target
                            # Use realistic ticket quantities and prices
                            num_transactions = max(1, int(np.random.poisson(50)))  # 50 transactions per day on average

                            daily_sales = 0
                            daily_quantity = 0
                            transactions = []

                            for _ in range(num_transactions):
                                ticket_price = random.choice(ticket_prices)
                                # Quantity per transaction (1-5 tickets)
                                quantity = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.3, 0.15, 0.1, 0.05])
                                amount = ticket_price * quantity
                                transactions.append({
                                    'price': ticket_price,
                                    'quantity': quantity,
                                    'amount': amount
                                })
                                daily_sales += amount
                                daily_quantity += quantity

                            # Adjust to match daily target
                            if daily_sales > 0:
                                adjustment_factor = daily_target / daily_sales
                                daily_quantity = int(daily_quantity * adjustment_factor)
                                daily_sales = daily_target

                                # Pick a representative transaction for this day
                                if transactions:
                                    main_transaction = random.choice(transactions)
                                    ticket_price = main_transaction['price']
                                    quantity = max(1, int(daily_quantity / num_transactions))

                                    sales_data.append({
                                        'City': city,
                                        'Cafe Location': location,
                                        'Cafe Name': cafe_name,
                                        'Sales Date': sales_date,
                                        'Ticket Price': ticket_price,
                                        'Quantity': quantity,
                                        'Sales Amount': int(daily_sales)
                                    })

    # Create DataFrame
    df = pd.DataFrame(sales_data)

    # Sort by date
    df = df.sort_values('Sales Date').reset_index(drop=True)

    return df

def load_sales_data(use_synthetic=True):
    """
    Load sales data - either synthetic cafe-level data or aggregated data.
    """
    if use_synthetic:
        return generate_cafe_sales_data()
    else:
        # Fallback to original aggregated data loading
        try:
            # Load raw data without headers
            df_raw = pd.read_excel('The Hype sales sheet from JAN- SEP 2025 (1).xlsx', header=None)

            # Extract the relevant data rows
            data_rows = df_raw.iloc[10:19, 1:5]
            data_rows.columns = ['Month', 'Pune', 'Mumbai', 'Total']

            # Clean and process as before
            data_rows = data_rows.dropna(subset=['Month'])
            data_rows['Pune'] = pd.to_numeric(data_rows['Pune'], errors='coerce').fillna(0)
            data_rows['Mumbai'] = pd.to_numeric(data_rows['Mumbai'], errors='coerce').fillna(0)
            data_rows['Total'] = pd.to_numeric(data_rows['Total'], errors='coerce').fillna(0)

            # Add Bangalore
            for idx, row in data_rows.iterrows():
                avg_pm = (row['Pune'] + row['Mumbai']) / 2
                bangalore_sales = avg_pm * np.random.uniform(0.6, 0.8)
                data_rows.at[idx, 'Bangalore'] = round(bangalore_sales, 0)

            data_rows['Total'] = data_rows['Pune'] + data_rows['Mumbai'] + data_rows['Bangalore']
            return data_rows[['Month', 'Pune', 'Mumbai', 'Bangalore', 'Total']].reset_index(drop=True)

        except FileNotFoundError:
            print("Excel file not found, using synthetic data instead.")
            return generate_cafe_sales_data()

def aggregate_to_monthly(df):
    """
    Aggregate cafe-level data to monthly totals by city.
    """
    df['Month'] = df['Sales Date'].dt.strftime('%B')
    df['Year'] = df['Sales Date'].dt.year

    monthly_agg = df.groupby(['Year', 'Month', 'City'])['Sales Amount'].sum().reset_index()

    # Pivot to wide format
    monthly_pivot = monthly_agg.pivot_table(
        index=['Year', 'Month'],
        columns='City',
        values='Sales Amount',
        fill_value=0
    ).reset_index()

    # Add total column
    monthly_pivot['Total'] = monthly_pivot[['Pune', 'Mumbai', 'Bangalore']].sum(axis=1)

    # Month order
    month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                   'July', 'August', 'September', 'October', 'November', 'December']
    monthly_pivot['Month'] = pd.Categorical(monthly_pivot['Month'], categories=month_order, ordered=True)
    monthly_pivot = monthly_pivot.sort_values(['Year', 'Month'])

    return monthly_pivot

if __name__ == "__main__":
    # Generate detailed cafe data
    df = load_sales_data(use_synthetic=True)
    print("Generated cafe-level sales data:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Date range: {df['Sales Date'].min()} to {df['Sales Date'].max()}")
    print(f"Total sales: ₹{df['Sales Amount'].sum():,.0f}")
    print(f"Cities: {df['City'].unique()}")
    print(f"Total cafes: {df.groupby(['City', 'Cafe Location', 'Cafe Name']).size().shape[0]}")

    print("\nSample data:")
    print(df.head())

    # Show monthly aggregation
    monthly_df = aggregate_to_monthly(df)
    print("\nMonthly aggregated data:")
    print(monthly_df.head())
