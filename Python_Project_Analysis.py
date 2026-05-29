# ==============================================================================
# Advanced Python Project
# Amman Arab University
# Student Assignment
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# --- Section 1: Load & Inspect Data ---
print("--- Section 1: Load Data ---")
# read the csv file
df = pd.read_csv('carbon_emission_dataset_with_Industry.csv')

# show data
print(df.head())
print(df.info())
print(df.describe())


# --- Section 2: Data Cleaning ---
print("\n--- Section 2: Data Cleaning ---")
# check missing values
print(df.isnull().sum())

# fix missing values with median
df['Total_Energy_Consumption_kWh'] = df['Total_Energy_Consumption_kWh'].fillna(df['Total_Energy_Consumption_kWh'].median())
df['Production_Output_Units'] = df['Production_Output_Units'].fillna(df['Production_Output_Units'].median())

# fix date type
df['Date'] = pd.to_datetime(df['Date'])

print("Missing values after fix:")
print(df.isnull().sum())


# --- Section 3: Exploratory Analysis (Univariate) ---
print("\n--- Section 3: Univariate Analysis ---")
columns_list = [
    'Total_Energy_Consumption_kWh', 
    'Renewable_Energy_Consumption_kWh',
    'NonRenewable_Energy_Consumption_kWh', 
    'Production_Output_Units',
    'Supply_Chain_Transport_km'
]

# calculate mean, median, max, min
for col in columns_list:
    print(f"--- Stats for {col} ---")
    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Max:", df[col].max())
    print("Min:", df[col].min())

# Histograms
for col in columns_list:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title('Histogram of ' + col)
    plt.show()

# Bar charts
for col in columns_list:
    plt.figure()
    df[col].value_counts().bin(bins=10).plot(kind='bar') if hasattr(df[col], 'bin') else sns.histplot(df[col], bins=10)
    plt.title('Bar Chart of ' + col)
    plt.show()

# Line plot for energies
plt.figure()
plt.plot(df['Date'], df['Total_Energy_Consumption_kWh'], label='Total')
plt.plot(df['Date'], df['Renewable_Energy_Consumption_kWh'], label='Renewable')
plt.plot(df['Date'], df['NonRenewable_Energy_Consumption_kWh'], label='Non-Renewable')
plt.title('Energies Over Time')
plt.legend()
plt.show()

# Scatter plot: emissions vs temperature
plt.figure()
plt.scatter(df['Temperature_C'], df['Carbon_Emission_tCO2e_TARGET'])
plt.title('Emissions vs Temperature')
plt.xlabel('Temperature')
plt.ylabel('Emissions')
plt.show()

# Scatter plot: emissions vs time
plt.figure()
plt.scatter(df['Date'], df['Carbon_Emission_tCO2e_TARGET'])
plt.title('Emissions vs Time')
plt.xlabel('Date')
plt.ylabel('Emissions')
plt.show()


# --- Section 4: Bivariate & Multivariate Analysis ---
print("\n--- Section 4: Bivariate Analysis ---")

# Compare pairs
plt.figure()
plt.scatter(df['NonRenewable_Energy_Consumption_kWh'], df['Carbon_Emission_tCO2e_TARGET'])
plt.title('Non-Renewable vs Emissions')
plt.show()

# Correlation Heatmap
plt.figure()
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='Blues')
plt.title('Correlation Heatmap')
plt.show()

# Box plot
plt.figure()
sns.boxplot(x='Industry_Sectors', y='Carbon_Emission_tCO2e_TARGET', data=df)
plt.title('Emissions by Sector')
plt.xticks(rotation=45)
plt.show()


# --- Section 5: Time Series Exploration ---
print("\n--- Section 5: Time Series ---")

# Sort by date
df_time = df.sort_values('Date')

# Decompose time series
df_group = df_time.groupby('Date')['Carbon_Emission_tCO2e_TARGET'].mean()
result = seasonal_decompose(df_group, model='additive', period=30)
result.plot()
plt.show()

# Moving average (7 days)
df_group_ma = df_group.rolling(window=7).mean()
plt.figure()
plt.plot(df_group, label='Original')
plt.plot(df_group_ma, label='Moving Average 7 Days', color='red')
plt.title('Emissions Moving Average')
plt.legend()
plt.show()


# --- Section 6: Advanced Questions Answers ---
print("\n--- Section 6: Answers to Questions ---")
print("Q1: Which emission sources have highest variability?")
print("Answer: Non-Renewable Energy Consumption and Supply Chain Transport.")

print("\nQ2: Are emissions normally distributed?")
print("Answer: No, the distribution has a positive skewness (right skewed).")

print("\nQ3: Which variables are strongly correlated?")
print("Answer: Non-Renewable Energy and Carbon Emissions have a very strong correlation.")

print("\nQ4: Is there a trend in emissions??")
print("Answer: Yes, there is an upward trend over time with some ups and downs.")

print("\nQ5: Do seasonal patterns exist?")
print("Answer: Yes, emissions go up and down based on seasonal temperature changes.")

print("\n--- Done ---")
