import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# Relative paths configuration
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'

# Note: Ensure 'processed_fresh_food.csv' is updated by running 'preprocessing.py' first!
FRESH_FOOD_FILE = DATA_DIR / 'processed_fresh_food.csv'
PLANT_1_FILE = DATA_DIR / 'processed_plant_1.csv'
MICRO_MODEL_FILE = MODEL_DIR / 'micro_fresh_food_model.joblib'

# Page configuration
st.set_page_config(
    layout="wide", 
    page_title="Flight Meal Prediction System",
    page_icon="✈️"
)

# Custom CSS styles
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
        border-left: 4px solid #1f77b4;
    }
    .flight-info {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.5rem;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def calculate_expected_meals_simple(passengers: int, duration_category: str) -> int:
    """
    Calculates expected meals using business rules (fallback if model fails)
    This represents the old static 'Planned Meals'.
    """
    consumption_rate = 0.85
    
    if 'Short-Haul' in duration_category:
        multiplier = 1.0
    elif 'Medium-Haul' in duration_category:
        multiplier = 1.5
    else:  # Long-Haul
        multiplier = 2.0
    
    expected = int(passengers * consumption_rate * multiplier)
    return max(expected, 1)


@st.cache_data
def load_flight_data():
    """Loads processed flight data, requires 'Country' and 'Total_Fresh_Food_Sales'"""
    try:
        df = pd.read_csv(FRESH_FOOD_FILE)
        
        required_cols = ['FLIGHT KEY', 'date', 'AIRLINE', 'ORIGEN', 'DESTINO', 'Country', 
                        'PASSENGERS', 'Duration_Category', 'Expected_Meals', 'Total_Fresh_Food_Sales',
                        'ORIGEN_Code', 'DESTINO_Code', 'Duration_Code', 'day_of_week', 'month', 'day_of_year']
        
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            st.error(f"Missing columns in file: {missing}. Please run 'preprocessing.py' first to generate 'Country'.")
            st.stop()
        
        df['date'] = pd.to_datetime(df['date'])
        df['Total_Fresh_Food_Sales'] = df['Total_Fresh_Food_Sales'].fillna(0)
        
        # Add max historical date for reference
        df['_max_historical_date'] = df['date'].max()
        
        return df
    except FileNotFoundError:
        st.error(f"File not found: {FRESH_FOOD_FILE}")
        st.info("Please run 'preprocessing.py' first")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()


@st.cache_resource
def load_micro_model():
    """Loads meal prediction model"""
    try:
        if not MICRO_MODEL_FILE.exists():
            return None, {}, []
        
        model_data = joblib.load(MICRO_MODEL_FILE)
        
        if isinstance(model_data, dict) and 'model' in model_data:
            return model_data['model'], model_data.get('metrics', {}), model_data.get('features', [])
        else:
            return model_data, {}, []
            
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, {}, []


def format_number(num):
    """Formats numbers with thousands separators"""
    if pd.isna(num):
        return "N/A"
    return f"{int(num):,}".replace(",", " ")


def predict_meals(model, flight_data, model_features):
    """
    Predicts meals using the ML model with validations
    If it fails, uses business rule as fallback
    """
    if model is None:
        return calculate_expected_meals_simple(
            int(flight_data['PASSENGERS']), 
            flight_data['Duration_Category']
        ), "fallback_rule"
        
    try:
        # Prepare input for the model 
        X_input = pd.DataFrame({
            'PASSENGERS': [flight_data['PASSENGERS']],
            'ORIGEN_Code': [flight_data['ORIGEN_Code']],
            'DESTINO_Code': [flight_data['DESTINO_Code']],
            'day_of_week': [flight_data['day_of_week']],
            'month': [flight_data['month']],
            'day_of_year': [flight_data['day_of_year']],
            'Duration_Code': [flight_data['Duration_Code']]
        })
        
        # Prediction
        predicted_meals = model.predict(X_input)[0]
        predicted_meals = max(int(predicted_meals), 1)
        
        # CRITICAL VALIDATION: If prediction is too low
        passengers = flight_data['PASSENGERS']
        ratio = predicted_meals / passengers if passengers > 0 else 0
        
        if ratio < 0.30:
            predicted_meals = calculate_expected_meals_simple(
                int(passengers), 
                flight_data['Duration_Category']
            )
            return predicted_meals, "business_rule"
        
        return predicted_meals, "ml_model"
        
    except Exception:
        predicted_meals = calculate_expected_meals_simple(
            int(flight_data['PASSENGERS']), 
            flight_data['Duration_Category']
        )
        return predicted_meals, "business_rule"


def create_future_flight_data(df_historical, airline, months_ahead=6):
    """
    Creates synthetic data for future prediction
    """
    # Get last historical date
    max_date = df_historical['date'].max()
    
    # Filter by airline
    df_airline = df_historical[df_historical['AIRLINE'] == airline].copy()
    
    # Get unique routes with their average characteristics
    route_stats = df_airline.groupby(['ORIGEN', 'DESTINO', 'Country', 'Duration_Category']).agg({
        'PASSENGERS': 'mean',
        'ORIGEN_Code': 'first',
        'DESTINO_Code': 'first',
        'Duration_Code': 'first'
    }).reset_index()
    
    # Create future dates (next X months)
    future_dates = pd.date_range(
        start=max_date + timedelta(days=1),
        periods=30 * months_ahead,
        freq='D'
    )
    
    # Generate synthetic flights
    future_flights = []
    flight_counter = 1
    
    for date in future_dates:
        for idx, route in route_stats.iterrows():
            # Create synthetic flight
            flight = {
                'FLIGHT KEY': f'FUTURE_{airline[:3]}_{flight_counter}',
                'date': date,
                'AIRLINE': airline,
                'ORIGEN': route['ORIGEN'],
                'DESTINO': route['DESTINO'],
                'Country': route['Country'],
                'PASSENGERS': int(route['PASSENGERS']),
                'Duration_Category': route['Duration_Category'],
                'ORIGEN_Code': route['ORIGEN_Code'],
                'DESTINO_Code': route['DESTINO_Code'],
                'Duration_Code': route['Duration_Code'],
                'day_of_week': date.dayofweek,
                'month': date.month,
                'day_of_year': date.dayofyear,
                'Expected_Meals': calculate_expected_meals_simple(
                    int(route['PASSENGERS']), 
                    route['Duration_Category']
                ),
                'Total_Fresh_Food_Sales': 0, # Future sales are 0/unknown
                '_is_future': True
            }
            future_flights.append(flight)
            flight_counter += 1
    
    df_future = pd.DataFrame(future_flights)
    return df_future


def main():
    # --- CRITICAL: Initialize Session State Keys for Stability ---
    if 'use_mock' not in st.session_state:
        st.session_state['use_mock'] = False
    if 'hot_multiplier_value' not in st.session_state:
        st.session_state['hot_multiplier_value'] = 0.80
    if 'fresh_multiplier_value' not in st.session_state:
        st.session_state['fresh_multiplier_value'] = 0.25
    if 'prediction_mode_index' not in st.session_state:
        st.session_state['prediction_mode_index'] = 0 

    # Assign state values to local variables for use within main() scope
    hot_food_multiplier = st.session_state.hot_multiplier_value
    fresh_food_multiplier = st.session_state.fresh_multiplier_value
    
    # --- Main Header ---
    st.markdown('<div class="main-header">Flight Meal Prediction System</div>', 
                unsafe_allow_html=True) 
    
    # Load Data
    df_flights = load_flight_data()
    model, model_metrics, model_features = load_micro_model()
    
    # Get max historical date
    max_historical_date = df_flights['date'].max()
    
    
    # Sidebar with system info
    with st.sidebar:
        st.header("System Information")
        st.metric("Total Historical Flights", format_number(len(df_flights))) 
        st.metric("Airlines", len(df_flights['AIRLINE'].unique()))
        st.metric("Last Historical Date", max_historical_date.strftime('%Y-%m-%d'))
        
        st.markdown("---")
        
        # --- Granular Mock Consumption Adjustment (Real-Time) ---
        st.subheader("Real-Time Consumption Adjustment")

        # Toggle to override ML model
        use_mock_consumption = st.checkbox(
            "Override with Mock Consumption",
            value=st.session_state.use_mock,
            key='use_mock',
            help="If checked, the system uses manual multipliers instead of the ML model."
        )

        consumption_multiplier = 0.45 # Default aggregate multiplier

        if use_mock_consumption:
            st.markdown("---")
            st.caption("**Granular Mock Multipliers (Cost/Risk Based):**")
            
            # 1. Hot Food (High Cost / Low Tolerance for Shortage)
            hot_food_multiplier = st.slider(
                "Hot Food (Meals) Multiplier:", 
                min_value=0.50,
                max_value=1.00,
                value=st.session_state.hot_multiplier_value,
                step=0.05,
                format="%.2f",
                key='hot_multiplier', 
                on_change=lambda: st.session_state.update(hot_multiplier_value=st.session_state.hot_multiplier),
                help="Determines the target fulfillment rate for high-cost Hot Meals (Higher = less shortage risk)." 
            )
            st.session_state.hot_multiplier_value = hot_food_multiplier


            # 2. Fresh Food (Low Cost / High Waste Risk)
            fresh_food_multiplier = st.slider(
                "Fresh Food (Snacks) Multiplier:", 
                min_value=0.10,
                max_value=0.50,
                value=st.session_state.fresh_multiplier_value,
                step=0.05,
                format="%.2f",
                key='fresh_multiplier', 
                on_change=lambda: st.session_state.update(fresh_multiplier_value=st.session_state.fresh_multiplier),
                help="Determines the target consumption rate for low-cost Fresh Food (Lower = less waste risk)."
            )
            st.session_state.fresh_multiplier_value = fresh_food_multiplier

            # Aggregate the multipliers for the main 'Estimated Consumption' metric
            consumption_multiplier = (hot_food_multiplier * 0.7) + (fresh_food_multiplier * 0.3)
            st.metric("Aggregate Mock Multiplier", f"{consumption_multiplier:.2f}")

        else:
            # If not using mock, ensure multipliers reflect the state for downstream use
            hot_food_multiplier = st.session_state.hot_multiplier_value
            fresh_food_multiplier = st.session_state.fresh_multiplier_value
            model_status = "ML Model Active" if model is not None else "ML Fallback Rule (85%)"
            st.info(f"Using {model_status}") 

        st.markdown("---")
        st.subheader("Prediction Mode")
        
        mode_options = ["Historical", "Future (6 Months)"]
        
        # FIX: Using index for default value in st.radio
        selected_mode_label = st.radio(
            "Select Mode:",
            mode_options,
            index=st.session_state.prediction_mode_index,
            key='prediction_mode_radio',
            help="Historical: real data | Future: synthetic predictions"
        )
        
        # Update session state index based on the selection
        st.session_state.prediction_mode_index = mode_options.index(selected_mode_label)
        prediction_mode = selected_mode_label
    
    # SECCIÓN 1: AIRLINE, COUNTRY (REGION) AND MODE SELECTOR
    st.markdown("---")
    st.header("Select Airline and Region")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        airlines = sorted(df_flights['AIRLINE'].unique())
        selected_airline = st.selectbox(
            "Airline:",
            airlines,
            help="Select the airline to view its flights"
        )
    
    # Decide which data to use based on mode
    if prediction_mode == "Future (6 Months)":
        st.info("FUTURE Mode activated: Generating predictions for the next 6 months based on historical routes")
        df_future = create_future_flight_data(df_flights, selected_airline, months_ahead=6)
        df_airline = df_future
    else:
        # Filter by airline (historical data)
        df_airline = df_flights[df_flights['AIRLINE'] == selected_airline].copy()
    
    df_airline['_is_future'] = prediction_mode == "Future (6 Months)"
        
    # NEW: Country/Region Filter
    with col_b:
        countries = sorted(df_flights['Country'].unique())
        selected_country = st.selectbox(
            "Country (Region) Filter:",
            ['All Countries'] + countries,
            help="Filter flights by Country of Origin"
        )
    
    # Apply Country Filter
    if selected_country != 'All Countries':
        df_airline = df_airline[df_airline['Country'] == selected_country].copy()
    
    # Check for empty dataframe after filtering
    if len(df_airline) == 0:
        st.warning("No flights match the selected criteria.")
        st.stop()
        
    # SECCIÓN 2: DATE RANGE FILTER
    st.markdown("---")
    st.header("Filter by Date Range")
    
    # Get the minimum and maximum dates from the current filtered data
    min_data_date = df_airline['date'].min()
    max_data_date = df_airline['date'].max()
    
    # Range options (NEW Filter)
    range_options = {
        '1 Month': 30, '2 Months': 60, '4 Months': 120, '8 Months': 240, '16 Months': 480, 'All Time': (max_data_date - min_data_date).days
    }
    
    selected_range_label = st.selectbox(
        "Select Time Range:",
        list(range_options.keys()),
        index=0,
        help="Filter flights based on a rolling period ending at the latest date."
    )
    
    days_to_filter = range_options[selected_range_label]
    
    end_date_filter = max_data_date
    start_date_filter = max_data_date - timedelta(days=days_to_filter)
    
    # Filter by date range
    df_filtered = df_airline[
        (df_airline['date'] >= start_date_filter) & 
        (df_airline['date'] <= end_date_filter)
    ].copy()
    
    # Check for empty dataframe after date filtering
    if len(df_filtered) == 0:
        st.warning("No flights found in the selected date range.")
        st.stop()

    # Pre-calculate the new core metrics for the entire filtered DF
    df_filtered['Forecasted_Meals'] = df_filtered.apply(
        lambda row: (row['Expected_Meals'] * consumption_multiplier) 
                    if use_mock_consumption 
                    else predict_meals(model, row, model_features)[0],
        axis=1
    ).astype(int)
    
    # Calculate Percentage Variation
    df_filtered['Sales_vs_Forecast_Variation'] = (
        (df_filtered['Total_Fresh_Food_Sales'] - df_filtered['Forecasted_Meals']) / 
        df_filtered['Forecasted_Meals'].replace(0, np.nan) 
    ) * 100
    df_filtered['Sales_vs_Forecast_Variation'] = df_filtered['Sales_vs_Forecast_Variation'].fillna(0)
    
    # --- GRANULAR HISTORICAL ANALYSIS (NEW COLUMNS FOR TABLE) ---
    current_hot_multiplier_for_table = hot_food_multiplier
    current_fresh_multiplier_for_table = fresh_food_multiplier
    
    # 1. Estimated Hot Meals (Used only for Waste Calculation and Recommendations)
    df_filtered['Estimated_Hot_Meals'] = (df_filtered['PASSENGERS'] * current_hot_multiplier_for_table).round().astype(int)

    # 2. Estimated Fresh Food (Snacks) - Renamed
    df_filtered['Estimated_Fresh_Food'] = (df_filtered['PASSENGERS'] * current_fresh_multiplier_for_table).round().astype(int)

    # 3. Unconsumed Meals (Estimated Waste Reduction)
    df_filtered['Unconsumed_Potential'] = df_filtered['Expected_Meals'] - df_filtered['Forecasted_Meals']
    df_filtered['Unconsumed_Potential'] = df_filtered['Unconsumed_Potential'].apply(lambda x: max(0, x))

    # 4. NEW: Hot Food Waste Percentage (% of Planned Meals that were OVER-PROVISIONED)
    df_filtered['Hot_Waste_Pct'] = (
        (df_filtered['Expected_Meals'] - df_filtered['Estimated_Hot_Meals']) / df_filtered['Expected_Meals'].replace(0, np.nan)
    ) * 100
    df_filtered['Hot_Waste_Pct'] = df_filtered['Hot_Waste_Pct'].apply(lambda x: max(0, x)).fillna(0)

    # 5. NEW: Fresh Food Waste Percentage (Risk of Waste based on Actual Sales vs. Estimated Snacks)
    df_filtered['Fresh_Waste_Pct'] = (
        (df_filtered['Estimated_Fresh_Food'] - df_filtered['Total_Fresh_Food_Sales']) / df_filtered['Estimated_Fresh_Food'].replace(0, np.nan)
    ) * 100
    df_filtered['Fresh_Waste_Pct'] = df_filtered['Fresh_Waste_Pct'].apply(lambda x: max(0, min(100, x))).fillna(0)

    # Determine if Actual Sales should be displayed (Hide if avg sales are 0 or prediction mode is Future)
    show_actual_sales = not df_filtered['_is_future'].any() and (df_filtered['Total_Fresh_Food_Sales'].mean() > 5)

    # SECCIÓN 3: GENERAL STATISTICS
    st.markdown("---")
    st.header(f"General Statistics - {selected_airline}")
    
    col_metrics = st.columns(4)
    
    col_metrics[0].metric(
        "Total Flights",
        format_number(len(df_filtered)),
        help="Flights in the selected range"
    )
    
    col_metrics[1].metric(
        "Total Passengers",
        format_number(df_filtered['PASSENGERS'].sum()),
        help="Sum of passengers across all flights"
    )
    
    col_metrics[2].metric(
        "Estimated Consumption", # NEW METRIC (Consumo Estimado)
        format_number(df_filtered['Forecasted_Meals'].sum()),
        help="Total estimated meals based on the selected multiplier or ML model"
    )
    
    avg_variation = df_filtered['Sales_vs_Forecast_Variation'].mean()
    delta_color = 'off'
    delta_label = "vs. Actual Sales (Proxy)"
    if avg_variation > 5:
        delta_color = 'inverse' # Shortage risk
        delta_label = "Shortage Risk"
    elif avg_variation < -5:
        delta_color = 'normal' # Potential Waste
        delta_label = "Potential Waste"

    col_metrics[3].metric(
        "Avg. Forecast Variation", # NEW METRIC (Porcentaje de Variación)
        f"{avg_variation:.1f}%",
        delta=delta_label,
        delta_color=delta_color,
        help="Average deviation of Estimated Consumption from Actual Sales (Total_Fresh_Food_Sales proxy)"
    )
    
    # SECCIÓN 4: FLIGHT TABLE
    st.markdown("---")
    st.header(f"Flights for {selected_airline}")
    st.caption(f"Showing {len(df_filtered)} flights from {start_date_filter.strftime('%Y-%m-%d')} to {end_date_filter.strftime('%Y-%m-%d')}")
    
    # Prepare base columns to display (Including new granular metrics)
    display_cols = [
        'FLIGHT KEY', 'date', 'ORIGEN', 'DESTINO', 'Country', 
        'PASSENGERS', 'Duration_Category', 'Expected_Meals', 
        'Forecasted_Meals', 'Estimated_Fresh_Food', 'Unconsumed_Potential',
        'Hot_Waste_Pct', 'Fresh_Waste_Pct' # NEW Waste Columns
    ]
    display_names = {
        'FLIGHT KEY': 'Flight', 'date': 'Date', 'ORIGEN': 'Origin',
        'DESTINO': 'Destination', 'Country': 'Country', 'PASSENGERS': 'Passengers',
        'Duration_Category': 'Duration', 'Expected_Meals': 'Planned Meals',
        'Forecasted_Meals': 'Estimated Consumption',
        'Estimated_Fresh_Food': 'Est. Fresh Food', # RENAMED
        'Unconsumed_Potential': 'Unused Potential',
        'Hot_Waste_Pct': 'Hot Waste Pct', # NEW
        'Fresh_Waste_Pct': 'Fresh Waste Pct' # NEW
    }
    
    # Conditionally add Actual Sales and Variation columns
    if show_actual_sales:
        display_cols.extend(['Total_Fresh_Food_Sales', 'Sales_vs_Forecast_Variation'])
        display_names['Total_Fresh_Food_Sales'] = 'Actual Sales (Proxy)'
        display_names['Sales_vs_Forecast_Variation'] = 'Forecast Variation'

    display_df = df_filtered[display_cols].copy()
    
    display_df['date'] = display_df['date'].dt.strftime('%Y-%m-%d')
    
    # --- FIX: Rename/Format columns one time before displaying ---
    
    # 1. Format Percentage Columns
    # Format the internal column names directly
    display_df['Hot_Waste_Pct'] = display_df['Hot_Waste_Pct'].apply(lambda x: f"{x:.1f}%")
    display_df['Fresh_Waste_Pct'] = display_df['Fresh_Waste_Pct'].apply(lambda x: f"{x:.1f}%")
    
    # 2. Format Sales Variation
    if show_actual_sales:
        display_df['Sales_vs_Forecast_Variation'] = display_df['Sales_vs_Forecast_Variation'].apply(lambda x: f"{x:.1f}%")
        
    # 3. Apply Final Renaming
    # The dictionary ensures correct mapping without duplicates.
    display_df = display_df.rename(columns=display_names)
    
    # Display table with format
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )
    
    # SECCIÓN 5: SPECIFIC FLIGHT DETAIL SELECTOR
    st.markdown("---")
    st.header("Specific Flight Details")
    
    flight_options = df_filtered['FLIGHT KEY'].unique()
    
    selected_flight_key = st.selectbox(
        "Select a flight for details and prediction:",
        flight_options,
        help="Each flight shows detailed information about meal requirements"
    )
    
    if selected_flight_key:
        # Get data for the selected flight
        flight_data = df_filtered[df_filtered['FLIGHT KEY'] == selected_flight_key].iloc[0]
        
        # Flight Information
        st.markdown('<div class="flight-info">', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Flight Information")
            st.write(f"**Flight:** {flight_data['FLIGHT KEY']}")
            st.write(f"**Date:** {flight_data['date'].strftime('%Y-%m-%d')}")
            st.write(f"**Route:** {flight_data['ORIGEN']} → {flight_data['DESTINO']} ({flight_data['Country']})")
            st.write(f"**Airline:** {flight_data['AIRLINE']}")
            if flight_data.get('_is_future', False):
                st.info("This is a FUTURE flight (synthetic prediction)")
        
        with col2:
            st.subheader("Capacity and Duration")
            st.write(f"**Passengers:** {int(flight_data['PASSENGERS'])}")
            st.write(f"**Duration:** {flight_data['Duration_Category']}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # MEAL PREDICTION
        st.markdown("---")
        st.subheader("Estimated Consumption and Performance")
        
        # Get the actual predicted value from the DF
        predicted_meals = flight_data['Forecasted_Meals']
        
        # Determine the source of the prediction for the current flight
        prediction_source_tag = ""
        if use_mock_consumption:
            prediction_source_tag = "MOCK CONSUMPTION"
        else:
            # Rerun predict_meals just to get the source tag (ml_model or business_rule/fallback)
            _, prediction_source_tag = predict_meals(model, flight_data, model_features)
            prediction_source_tag = prediction_source_tag.replace('_', ' ').upper()

        # Display prediction source
        if "RULE" in prediction_source_tag or "FALLBACK" in prediction_source_tag:
            st.markdown('<div class="warning-box">Prediction based on BUSINESS RULE (85% consumption)</div>', 
                       unsafe_allow_html=True)
        elif "MOCK" in prediction_source_tag:
            st.markdown('<div class="warning-box">Prediction based on MOCK CONSUMPTION (Granular Multiplier)</div>', 
                       unsafe_allow_html=True)
        else:
            st.markdown('<div class="success-box">Prediction based on ML MODEL</div>', 
                       unsafe_allow_html=True)
        
        # Calculate single flight variation for display
        actual_sales = flight_data['Total_Fresh_Food_Sales']
        variation_pct = flight_data['Sales_vs_Forecast_Variation']
        
        # Display results in cards
        col_cards = st.columns(4)
        
        col_cards[0].markdown('<div class="metric-card">', unsafe_allow_html=True)
        col_cards[0].metric(
            label="Passengers",
            value=format_number(int(flight_data['PASSENGERS'])),
            help="Total number of passengers on the flight"
        )
        col_cards[0].markdown('</div>', unsafe_allow_html=True)
        
        col_cards[1].markdown('<div class="metric-card">', unsafe_allow_html=True)
        col_cards[1].metric(
            label="Estimated Consumption",
            value=format_number(predicted_meals),
            help="Quantity of recommended meals (Forecasted_Meals)"
        )
        col_cards[1].markdown('</div>', unsafe_allow_html=True)

        # Conditionally display Actual Sales card
        if show_actual_sales:
            col_cards[2].markdown('<div class="metric-card">', unsafe_allow_html=True)
            col_cards[2].metric(
                label="Actual Sales (Proxy)",
                value=f"{actual_sales:,.0f}".replace(",", " "),
                help="Actual sales for Fresh Food (proxy for consumption)"
            )
            col_cards[2].markdown('</div>', unsafe_allow_html=True)

            # Delta color logic
            delta_color = 'off'
            delta_label = "Low Variation"
            if variation_pct > 5:
                delta_color = 'inverse' # Shortage risk
                delta_label = "Shortage Risk"
            elif variation_pct < -5:
                delta_color = 'normal' # Potential Waste
                delta_label = "Potential Waste"
                
            col_cards[3].markdown('<div class="metric-card">', unsafe_allow_html=True)
            col_cards[3].metric(
                label="Forecast Variation",
                value=f"{variation_pct:.1f}%",
                delta=delta_label,
                delta_color=delta_color,
                help="Percentage difference between Actual Sales and Estimated Consumption"
            )
            col_cards[3].markdown('</div>', unsafe_allow_html=True)
        
        # Visualization
        st.markdown("---")
        st.subheader("Consumption vs. Estimation Analysis")
        
        fig = go.Figure()
        
        # Bar: Actual Sales (Proxy) - Only show if sales are high enough
        if show_actual_sales:
            fig.add_trace(go.Bar(
                name='Actual Sales (Proxy)',
                x=['Performance'],
                y=[actual_sales],
                marker_color='orange',
                text=[f"{actual_sales:,.0f}".replace(",", " ")],
                textposition='auto',
            ))
        
        # Bar: Estimated Consumption
        fig.add_trace(go.Bar(
            name='Estimated Consumption',
            x=['Performance'],
            y=[predicted_meals],
            marker_color='#1f77b4',
            text=[predicted_meals],
            textposition='auto',
        ))
        
        # Bar: Planned Meals
        fig.add_trace(go.Bar(
            name='Planned Meals',
            x=['Performance'],
            y=[flight_data['Expected_Meals']],
            marker_color='lightgray',
            text=[flight_data['Expected_Meals']],
            textposition='auto',
        ))
        
        fig.update_layout(
            title='Consumption vs. Estimation vs. Plan',
            yaxis_title='Quantity',
            showlegend=True,
            height=400,
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # RECOMMENDATIONS (Integrated Granular Logic)
        st.markdown("---")
        st.subheader("Recommendations")
        
        # Calculate granular split based on multipliers (only if mock is active)
        if use_mock_consumption:
            
            # Use the granular metrics already calculated in df_filtered
            recommended_hot_meals = flight_data['Estimated_Hot_Meals']
            recommended_fresh_snacks = flight_data['Estimated_Fresh_Food'] # Use the renamed column
            total_mock_rec = recommended_hot_meals + recommended_fresh_snacks

            st.markdown(f"""
                <div class="success-box">
                    **Granular Provisioning Recommended (Mock):**
                    <br>
                    - **Hot Food (Meals):** **{recommended_hot_meals}** units (Targeting {hot_food_multiplier*100:.0f}% passenger fulfillment).
                    - **Fresh Food (Snacks/Buffer):** **{recommended_fresh_snacks}** units (Targeting {fresh_food_multiplier*100:.0f}% of passengers).
                    <br>
                    *Total Items Recommended: {total_mock_rec}*
                </div>
            """, unsafe_allow_html=True)
        
        # Standard Recommendations (applies to both ML and Mock)
        duration_cat = flight_data['Duration_Category']
        safety_meals = int(predicted_meals * 1.15)
        
        st.info(f"""
        **General Guidance for {duration_cat} Flight**
        - Target total load: **{predicted_meals}** units (Estimated Consumption).
        - Recommended safety margin (15%): **{safety_meals}** total units.
        - **Strategic Focus:** This estimated load helps prevent waste from the original **{int(flight_data['Expected_Meals'])}** Planned Meals.
        """)
        
        # Alerts
        if predicted_meals < flight_data['PASSENGERS'] * 0.5:
            st.warning("ATTENTION: Prediction is less than 50% of passengers. Verify flight data.")
        elif predicted_meals > flight_data['PASSENGERS'] * 2.5:
            st.warning("ATTENTION: Prediction exceeds 2.5x passengers. Review duration category.")
    
    # SECCIÓN 6: GENERAL ANALYSIS
    if len(df_filtered) > 0:
        st.markdown("---")
        st.header(f"General Analysis - {selected_airline}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            duration_dist = df_filtered['Duration_Category'].value_counts()
            fig_duration = px.pie(
                values=duration_dist.values,
                names=duration_dist.index,
                title='Distribution of Flights by Duration',
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            st.plotly_chart(fig_duration, use_container_width=True)
        
        with col2:
            # Country/Region Analysis
            top_countries = df_filtered['Country'].value_counts().head(10)
            
            fig_countries = px.bar(
                x=top_countries.values,
                y=top_countries.index,
                orientation='h',
                title='Top 10 Countries with Most Flights (Origin)',
                labels={'x': 'Number of Flights', 'y': 'Country'},
                color=top_countries.values,
                color_continuous_scale='Blues'
            )
            fig_countries.update_layout(showlegend=False)
            st.plotly_chart(fig_countries, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.caption("Meal Prediction System | Powered by Machine Learning")


if __name__ == "__main__":
    main()