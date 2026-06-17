from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import datetime
import plotly.express as px
import plotly.utils
import json

app = Flask(__name__)
app.secret_key = "indian_retail_secret_key"

# --- CONSTANTS ---
INDIAN_CITIES = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Ahmedabad", "Chennai", "Kolkata", "Surat", "Pune", "Jaipur", "Lucknow", "Kanpur", "Nagpur", "Indore", "Thane", "Bhopal", "Visakhapatnam", "Pimpri-Chinchwad", "Patna", "Vadodara", "Ghaziabad", "Ludhiana", "Agra", "Nashik", "Ranchi", "Faridabad", "Meerut", "Rajkot", "Kalyan-Dombivli", "Vasai-Virar", "Varanasi", "Srinagar", "Aurangabad", "Dhanbad", "Amritsar", "Navi Mumbai", "Allahabad", "Howrah", "Gwalior", "Jabalpur", "Coimbatore", "Vijayawada", "Jodhpur", "Madurai", "Raipur"]
DEPT_NAMES = ["Men's Apparel", "Women's Apparel", "Kids' Apparel", "Footwear", "Home Appliances", "Electronics", "Computers & Laptops", "Mobile Phones", "Cameras", "Jewelry", "Groceries", "Snacks & Beverages", "Dairy Products", "Frozen Food", "Meat & Seafood", "Bakery", "Personal Care", "Beauty Products", "Pharmacy", "Baby Care", "Furniture", "Kitchenware", "Decor", "Bedding & Bath", "Tools & Hardware", "Gardening Supplies", "Automotive Parts", "Tires & Batteries", "Pet Supplies", "Sports Equipment", "Outdoor Gear", "Toys & Games", "Books & Stationery", "Music & Movies", "Office Supplies", "Crafts & Sewing", "Party Supplies", "Luggage & Travel", "Cleaning Supplies", "Optical", "Photo Center", "Financial Services", "Insurance", "Wireless Plans", "Gift Cards"]

# User setup
USERS = {"admin": {'password': 'admin_password', 'role': 'admin'}}
for i, city in enumerate(INDIAN_CITIES):
    username = f"{city.lower().replace(' ', '_').replace('-', '_')}_manager"
    password = f"{city.lower()[:4]}_pass"
    USERS[username] = {"password": password, "role": "user", "store_id": i + 1}

model = None
features_df = None
stores_df = None
features_list = ['Store', 'Dept', 'IsHoliday', 'Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5', 'CPI', 'Unemployment', 'Type', 'Size', 'Year', 'Month', 'Week', 'Day']

def train_model():
    global model, features_df, stores_df
    train = pd.read_csv('train.csv')
    stores = pd.read_csv('stores.csv')
    features = pd.read_csv('features.csv')
    
    features[['CPI', 'Unemployment']] = features.groupby('Store')[['CPI', 'Unemployment']].ffill()
    features['Temperature'] = (features['Temperature'] - 32) * 5 / 9
    stores['Store'] = range(1, len(stores) + 1)
    stores['City'] = INDIAN_CITIES[:len(stores)]
    
    df = train.merge(features, on=['Store', 'Date', 'IsHoliday'], how='left')
    df = df.merge(stores, on=['Store'], how='left')
    
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Day'] = df['Date'].dt.day
    df['Type'] = df['Type'].map({'A': 1, 'B': 2, 'C': 3})
    df.fillna(0, inplace=True)
    df['IsHoliday'] = df['IsHoliday'].astype(int)
    
    X = df[features_list]
    y = df['Weekly_Sales']
    
    model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X, y)
    features_df = features
    stores_df = stores

train_model()

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u, p = request.form.get('username'), request.form.get('password')
        if u in USERS and USERS[u]['password'] == p:
            session['user'] = USERS[u]
            session['username'] = u
            return redirect(url_for('dashboard'))
        return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    if 'user' not in session: return redirect(url_for('login'))
    
    user = session['user']
    available_dates = sorted(features_df['Date'].unique())
    assigned_city_name = ""
    if user['role'] == 'user':
        assigned_city_name = stores_df[stores_df['Store'] == user['store_id']]['City'].values[0]

    # Initialize selected variables
    prediction = fuel_price = cpi_rate = is_holiday = temp_c = selected_city = graphJSON = None
    selected_store_id = selected_date = selected_dept = None 

    if request.method == 'POST':
        s_id = int(request.form.get('store_id')) if user['role'] == 'admin' else user['store_id']
        d_str = request.form.get('date')
        dept_name = request.form.get('dept')
        dept_id = DEPT_NAMES.index(dept_name) + 1
        
        selected_store_id = s_id
        selected_date = d_str
        selected_dept = dept_name

        # --- CRITICAL: THESE 3 LINES MUST BE HERE ---
        p_dt = datetime.datetime.strptime(d_str, '%Y-%m-%d')
        store_row = stores_df[stores_df['Store'] == s_id]
        selected_city = store_row['City'].values[0]
        # --------------------------------------------

        feat = features_df[(features_df['Store'] == s_id) & (features_df['Date'] == d_str)].copy()
        
        if feat.empty:
            feat = features_df[features_df['Store'] == s_id].iloc[-1:].copy()
        
        if not feat.empty:
            try:
                # Safely parse values
                raw_holiday = feat.get('IsHoliday', pd.Series([0])).values[0]
                safe_holiday = 0 if pd.isna(raw_holiday) else int(bool(raw_holiday))
                
                # ... the rest of the dataframe builder continues ...

                raw_type = store_row.get('Type', pd.Series(['A'])).values[0] if not store_row.empty else 'A'
                safe_type = {'A': 1, 'B': 2, 'C': 3}.get(raw_type, 1)

                # Build the dataframe safely
                inp = pd.DataFrame([{
                    'Store': s_id, 
                    'Dept': dept_id, 
                    'IsHoliday': safe_holiday,
                    'Temperature': feat.get('Temperature', pd.Series([0])).values[0], 
                    'Fuel_Price': feat.get('Fuel_Price', pd.Series([0])).values[0],
                    'MarkDown1': feat.get('MarkDown1', pd.Series([0])).values[0], 
                    'MarkDown2': feat.get('MarkDown2', pd.Series([0])).values[0],
                    'MarkDown3': feat.get('MarkDown3', pd.Series([0])).values[0], 
                    'MarkDown4': feat.get('MarkDown4', pd.Series([0])).values[0],
                    'MarkDown5': feat.get('MarkDown5', pd.Series([0])).values[0], 
                    'CPI': feat.get('CPI', pd.Series([0])).values[0],
                    'Unemployment': feat.get('Unemployment', pd.Series([0])).values[0], 
                    'Type': safe_type,
                    'Size': store_row.get('Size', pd.Series([0])).values[0] if not store_row.empty else 0, 
                    'Year': p_dt.year, 
                    'Month': p_dt.month,
                    'Week': int(p_dt.isocalendar()[1]), 
                    'Day': p_dt.day
                }]).fillna(0)
                
                # Make Predictions
                prediction = round(model.predict(inp[features_list])[0], 2)
                
                # Setup Display Variables safely
                fuel_val = feat.get('Fuel_Price', pd.Series([0])).values[0]
                cpi_val = feat.get('CPI', pd.Series([0])).values[0]
                temp_val = feat.get('Temperature', pd.Series([0])).values[0]
                
                fuel_price = round(fuel_val * 80, 2) if not pd.isna(fuel_val) else 0.0
                cpi_rate = round(cpi_val, 2) if not pd.isna(cpi_val) else 0.0
                is_holiday = "Yes" if safe_holiday == 1 else "No"
                temp_c = round(temp_val, 1) if not pd.isna(temp_val) else 0.0

                # Feature Importance Chart
                importances = model.feature_importances_
                feat_imp_df = pd.DataFrame({'Feature': features_list, 'Importance': importances})
                feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=True).tail(10) 
                
                fig = px.bar(feat_imp_df, x='Importance', y='Feature', orientation='h',
                             title=f"Decision Factors for {d_str}",
                             color='Importance',
                             color_continuous_scale='pinkyl',
                             template="plotly_white")
                
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#2c3e50"),
                    xaxis=dict(title_font=dict(color="#d63384"), tickfont=dict(color="#d63384"), gridcolor='rgba(0,0,0,0.1)'),
                    yaxis=dict(title_font=dict(color="#d63384"), tickfont=dict(color="#d63384"), gridcolor='rgba(0,0,0,0.1)')
                )

                graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

            except Exception as e:
                print(f"CRASH IN DATAFRAME BUILDER: {type(e).__name__} - {e}")

    return render_template('dashboard.html', user=user, assigned_city=assigned_city_name,
                           cities=stores_df.to_dict('records'), dates=available_dates, 
                           depts=DEPT_NAMES, prediction=prediction, city=selected_city, 
                           fuel=fuel_price, cpi=cpi_rate, holiday=is_holiday, temp=temp_c,
                           graphJSON=graphJSON, 
                           selected_store=selected_store_id, 
                           selected_date=selected_date, 
                           selected_dept=selected_dept)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)