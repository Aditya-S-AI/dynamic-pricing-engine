import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

st.set_page_config(page_title="Dynamic Pricing Engine", layout="wide")
st.title("💰 Dynamic Pricing Engine")
st.markdown("AI-powered real-time price optimization for e-commerce")

@st.cache_resource
def load_model():
    try:
        with open('pricing_model.pkl', 'rb') as f:
            return pickle.load(f)
    except:
        st.error("Model not found! Run model.py first.")
        return None

model_data = load_model()

st.sidebar.header("📊 Product Configuration")

product_name = st.sidebar.text_input("Product Name", "Sample Product")
category = st.sidebar.selectbox("Category", 
    ["Electronics", "Clothing", "Food", "Home", "Sports"])
base_price = st.sidebar.number_input("Base Price (₹)", 1.0, 1000.0, 100.0)
stock = st.sidebar.slider("Current Stock", 0, 200, 50)
demand = st.sidebar.slider("7-Day Demand", 0, 1000, 100)
competitor_ratio = st.sidebar.slider("Competitor Price Ratio", 0.5, 2.0, 1.0)
season = st.sidebar.slider("Season Factor", 0.5, 2.0, 1.0)
rating = st.sidebar.slider("Customer Rating", 1.0, 5.0, 4.0)

optimal_price = base_price  # default value

if st.sidebar.button("💰 Calculate Optimal Price", type="primary"):
    if model_data:
        input_dict = {
            'base_price': base_price,
            'stock_level': stock,
            'demand_7day': demand,
            'competitor_price_ratio': competitor_ratio,
            'season_factor': season,
            'customer_rating': rating
        }
        
        for cat in ['Electronics', 'Clothing', 'Food', 'Home', 'Sports']:
            input_dict[f'category_{cat}'] = 1 if cat == category else 0
        
        input_df = pd.DataFrame([input_dict])[model_data['feature_cols']]
        
        optimal_price = model_data['model'].predict(input_df)[0]
        price_change = ((optimal_price / base_price) - 1) * 100
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Base Price", f"₹{base_price:.2f}")
        col2.metric("Optimal Price", f"₹{optimal_price:.2f}", 
                    delta=f"{price_change:.1f}%")
        col3.metric("Revenue Impact", f"₹{(optimal_price - base_price):.2f}")
        
        st.subheader("📈 Price Adjustment Factors")
        
        factors = {
            'Demand Impact': f"{(demand/1000)*30:.1f}% increase",
            'Stock Adjustment': f"{((1 - stock/200)*20):.1f}% {'increase' if stock < 50 else 'decrease'}",
            'Competitor Adjustment': f"{((competitor_ratio-1)*15):.1f}% {'increase' if competitor_ratio > 1 else 'decrease'}",
            'Seasonal Factor': f"{((season-1)*10):.1f}% {'increase' if season > 1 else 'decrease'}"
        }
        
        for factor, value in factors.items():
            st.write(f"- **{factor}:** {value}")

        # Market comparison section
        st.header("📊 Market Overview")
        
        try:
            df = pd.read_csv('products.csv')
            
            st.subheader("🎯 Your Product vs Market Average")
            
            col1, col2, col3, col4 = st.columns(4)
            
            market_avg_price = df[df['category'] == category]['optimal_price'].mean()
            market_avg_demand = df[df['category'] == category]['demand_7day'].mean()
            
            col1.metric("Your Optimal Price", f"${optimal_price:.2f}", 
                        delta=f"vs Market Avg ${market_avg_price:.2f}")
            col2.metric("Your Demand", f"{demand} units",
                        delta=f"vs Market Avg {market_avg_demand:.0f} units")
            col3.metric("Your Stock", f"{stock} units")
            col4.metric("Your Rating", f"{rating}/5.0")
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Price Distribution by Category")
                fig = px.box(df, x='category', y='optimal_price', 
                             title="Optimal Price Ranges by Category")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Your Position in Market")
                cat_df = df[df['category'] == category]
                fig = px.scatter(cat_df, x='demand_7day', y='optimal_price',
                                size='stock_level', 
                                title=f"{category} - Market Positioning")
                fig.add_scatter(x=[demand], y=[optimal_price], 
                               mode='markers', marker=dict(size=20, symbol='star', color='red'),
                               name='Your Product')
                st.plotly_chart(fig, use_container_width=True)
                
        except FileNotFoundError:
            st.info("Run model.py first to see market analytics.")