import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

def setup_data():
    """Setup and prepare the medical examination data"""
    # Cek jika file sudah ada
    if os.path.exists('medical_examination.csv'):
        df = pd.read_csv('medical_examination.csv')
        print("Loaded existing medical_examination.csv")
    else:
        print("Creating synthetic data...")
        np.random.seed(42)
        n_samples = 70000
        
        data = {
            'id': range(n_samples),
            'age': np.random.randint(10000, 25000, n_samples),
            'gender': np.random.choice([1, 2], n_samples, p=[0.5, 0.5]),
            'height': np.random.normal(170, 8, n_samples).astype(int),
            'weight': np.random.normal(70, 15, n_samples),
            'ap_hi': np.random.normal(120, 20, n_samples).astype(int),
            'ap_lo': np.random.normal(80, 15, n_samples).astype(int),
            'cholesterol': np.random.choice([1, 2, 3], n_samples, p=[0.7, 0.2, 0.1]),
            'gluc': np.random.choice([1, 2, 3], n_samples, p=[0.8, 0.15, 0.05]),
            'smoke': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'alco': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            'active': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
            'cardio': np.random.choice([0, 1], n_samples, p=[0.55, 0.45])
        }
        
        df = pd.DataFrame(data)
        
        # Clean data
        df['ap_hi'] = np.clip(df['ap_hi'], 90, 200)
        df['ap_lo'] = np.clip(df['ap_lo'], 60, 120)
        df['height'] = np.clip(df['height'], 140, 200)
        df['weight'] = np.clip(df['weight'], 40, 150)
        
        df.to_csv('medical_examination.csv', index=False)
        print("Created medical_examination.csv")
    
    return df

# Load data
df = setup_data()

# Continue dengan kode medical_data_visualizer.py yang sudah saya berikan sebelumnya
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Import the data from medical_examination.csv and assign it to the df variable.
df = pd.read_csv('medical_examination.csv')

# 2. Add an overweight column to the data.
# Calculate BMI (weight in kg / (height in meters)^2)
df['overweight'] = (df['weight'] / ((df['height'] / 100) ** 2) > 25).astype(int)

# 3. Normalize data by making 0 always good and 1 always bad.
# For cholesterol and gluc: 1 = good (0), >1 = bad (1)
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

# 4. Draw the Categorical Plot in the draw_cat_plot function
def draw_cat_plot():
    # 5. Create DataFrame for cat plot using pd.melt
    df_cat = pd.melt(df, id_vars=['cardio'], 
                     value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])
    
    # 6. Group and reformat the data to split it by 'cardio'
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index()
    df_cat = df_cat.rename(columns={0: 'total'})
    
    # 7. Convert the data into long format and create a chart
    fig = sns.catplot(x='variable', y='total', hue='value', col='cardio', 
                      data=df_cat, kind='bar').fig
    
    # 8. Get the figure for the output and store it in the fig variable
    return fig

# 9. Draw the Heat Map in the draw_heat_map function
def draw_heat_map():
    # 10. Clean the data in the df_heat variable by filtering out incorrect data
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &  # diastolic <= systolic
        (df['height'] >= df['height'].quantile(0.025)) &  # height >= 2.5th percentile
        (df['height'] <= df['height'].quantile(0.975)) &  # height <= 97.5th percentile
        (df['weight'] >= df['weight'].quantile(0.025)) &  # weight >= 2.5th percentile
        (df['weight'] <= df['weight'].quantile(0.975))    # weight <= 97.5th percentile
    ]
    
    # 11. Calculate the correlation matrix
    corr = df_heat.corr()
    
    # 12. Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # 13. Set up the matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 14. Plot the correlation matrix using seaborn heatmap
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', center=0,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.5})
    
    return fig