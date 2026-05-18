import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import pickle

def create_product_data():
    np.random.seed(42)
    
    products = []
    categories = ['Electronics', 'Clothing', 'Food', 'Home', 'Sports']
    
    for i in range(100):
        product = {
            'product_id': f'PROD_{i:04d}',
            'category': np.random.choice(categories),
            'base_price': np.random.uniform(10, 500),
            'stock_level': np.random.randint(0, 200),
            'demand_7day': np.random.randint(0, 1000),
            'competitor_price_ratio': np.random.uniform(0.7, 1.3),
            'season_factor': np.random.uniform(0.5, 1.5),
            'customer_rating': np.random.uniform(1, 5),
        }
        products.append(product)
    
    df = pd.DataFrame(products)
    
    df['optimal_price'] = df['base_price'] * (
        1 + 0.3 * (df['demand_7day'] / 1000) 
        - 0.2 * (df['stock_level'] / 200)
        + 0.15 * (df['competitor_price_ratio'] - 1)
        + 0.1 * (df['season_factor'] - 1)
        + 0.05 * (df['customer_rating'] - 3)
    )
    
    return df

def train_pricing_model():
    print("Creating product dataset...")
    df = create_product_data()
    df.to_csv('products.csv', index=False)
    
    df_encoded = pd.get_dummies(df, columns=['category'])
    
    feature_cols = ['base_price', 'stock_level', 'demand_7day', 
                    'competitor_price_ratio', 'season_factor', 'customer_rating']
    feature_cols += [col for col in df_encoded.columns if 'category_' in col]
    
    X = df_encoded[feature_cols]
    y = df['optimal_price']
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    with open('pricing_model.pkl', 'wb') as f:
        pickle.dump({'model': model, 'feature_cols': feature_cols}, f)
    
    print("Pricing model trained and saved!")
    return model

if __name__ == "__main__":
    train_pricing_model()