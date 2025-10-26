import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from datetime import datetime, timedelta, date
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- RUTAS DE CONFIGURACIÓN (RELATIVAS) ---
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'

# Archivos de entrada
PLANT_1_RAW_FILE = DATA_DIR / 'Hackatlon Consumption and Estimation - Gategroup Dataset 1 de 2.csv'
FRESH_FOOD_RAW_FILE = DATA_DIR / 'result_hack 3.2 REDUCED A.csv'

# Archivos de salida
PLANT_1_OUTPUT = DATA_DIR / 'processed_plant_1.csv'
FRESH_FOOD_OUTPUT = DATA_DIR / 'processed_fresh_food.csv'

# --- Mapeo de IATA a País (Región) para el Dashboard (Hackathon) ---
IATA_TO_COUNTRY_MAPPING = {
    'GRU': 'Brazil', 'ACE': 'Spain', 'AGP': 'Spain', 'ALC': 'Spain', 'AMS': 'Netherlands',
    'ARN': 'Sweden', 'ASU': 'Paraguay', 'BCN': 'Spain', 'BER': 'Germany', 'BIO': 'Spain',
    'BLQ': 'Italy', 'BOG': 'Colombia', 'BRU': 'Belgium', 'CCS': 'Venezuela', 'CMN': 'Morocco',
    'COR': 'Argentina', 'CPH': 'Denmark', 'CUN': 'Mexico', 'DUB': 'Ireland', 'DUS': 'Germany',
    'EZE': 'Argentina', 'FCO': 'Italy', 'FLR': 'Italy', 'FNC': 'Portugal', 'FRA': 'Germany',
    'GRX': 'Spain', 'GVA': 'Switzerland', 'GYE': 'Ecuador', 'HAM': 'Germany', 'HAV': 'Cuba',
    'IBZ': 'Spain', 'JFK': 'USA', 'LCG': 'Spain', 'LGW': 'United Kingdom', 'LHR': 'United Kingdom',
    'LIM': 'Peru', 'LIS': 'Portugal', 'LPA': 'Spain', 'LUX': 'Luxembourg', 'LYS': 'France',
    'MAD': 'Spain', 'MAN': 'United Kingdom', 'MDE': 'Colombia', 'MIA': 'USA', 'MRS': 'France',
    'MUC': 'Germany', 'MVD': 'Uruguay', 'MXP': 'Italy', 'NAP': 'Italy', 'NCE': 'France',
    'NTE': 'France', 'OPO': 'Portugal', 'ORY': 'France', 'OSL': 'Norway', 'PDL': 'Portugal',
    'PMI': 'Spain', 'PRG': 'Czech Republic', 'PTY': 'Panama', 'PUJ': 'Dominican Republic',
    'PXO': 'Portugal', 'RAK': 'Morocco', 'SAP': 'Honduras', 'SDQ': 'Dominican Republic',
    'SSA': 'Brazil', 'STI': 'Dominican Republic', 'SVQ': 'Spain', 'TER': 'Portugal', 'TFN': 'Spain',
    'TFS': 'Spain', 'TLS': 'France', 'TLV': 'Israel', 'VCE': 'Italy', 'VGO': 'Spain',
    'VIE': 'Austria', 'VLC': 'Spain', 'VVI': 'Bolivia', 'WAW': 'Poland', 'ZRH': 'Switzerland',
    'UNKNOWN': 'Unknown'
}


def create_time_features(df_input):
    """Crea features temporales desde la columna date"""
    df_input['day_of_week'] = df_input['date'].dt.dayofweek
    df_input['month'] = df_input['date'].dt.month
    df_input['day_of_year'] = df_input['date'].dt.dayofyear
    df_input['year'] = df_input['date'].dt.year
    df_input['is_weekend'] = (df_input['date'].dt.dayofweek >= 5).astype(int)
    return df_input


def process_plant_data(file_path):
    """Procesa datos de Planta 1 (Series de Tiempo MACRO)"""
    logger.info("Procesando data de Planta 1 (Series de Tiempo)...")
    
    if not file_path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Validación de columnas requeridas
    required_cols = ['day', 'flights', 'passengers']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    
    df['date'] = pd.to_datetime(df['day'], format='%Y%m%d')
    df = create_time_features(df)
    df.sort_values(by='date', inplace=True)
    
    # Feature Engineering de Lag Features
    df['flights_lag_7'] = df['flights'].shift(7).fillna(df['flights'].mean()).astype(int)
    df['passengers_lag_7'] = df['passengers'].shift(7).fillna(df['passengers'].mean()).astype(int)
    df['flights_rolling_30'] = df['flights'].rolling(window=30, min_periods=1).mean().round().astype(int)
    df['passengers_rolling_30'] = df['passengers'].rolling(window=30, min_periods=1).mean().round().astype(int)
    
    columns_to_keep = ['date', 'flights', 'passengers', 'flights_lag_7', 'passengers_lag_7', 
                       'flights_rolling_30', 'passengers_rolling_30',
                       'day_of_week', 'month', 'day_of_year', 'year', 'is_weekend']
    
    df_processed = df[columns_to_keep]
    logger.info(f"Planta 1 procesada: {len(df_processed)} registros")
    return df_processed


def categorize_duration(hours):
    """Categoriza duración del vuelo"""
    if pd.isna(hours):
        return 'Medium-Haul (1.5 Meals)'
    if hours < 3.0:
        return 'Short-Haul (1 Meal)'
    elif hours <= 6.0:
        return 'Medium-Haul (1.5 Meals)'
    else:
        return 'Long-Haul (2+ Meals)'


def calculate_expected_meals(passengers, duration_category):
    """
    Calcula comidas esperadas basado en pasajeros y duración
    Regla: ~85% de los pasajeros consumen comida
    """
    consumption_rate = 0.85
    
    if duration_category == 'Short-Haul (1 Meal)':
        return int(passengers * consumption_rate * 1)
    elif duration_category == 'Medium-Haul (1.5 Meals)':
        return int(passengers * consumption_rate * 1.5)
    else:  # Long-Haul
        return int(passengers * consumption_rate * 2)


def process_fresh_food_data(file_path):
    """Procesa datos de Fresh Food (Consumo MICRO)"""
    logger.info("Procesando data de Fresh Food (Consumo/Catering)...")
    
    if not file_path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
    
    df = pd.read_csv(file_path, encoding='latin-1')
    
    # Filtrar solo Fresh Food y Hot Food
    FRESH_FOOD_CATEGORIES = ['Fresh Food', 'Hot Food']
    df_filtered = df[df['CATEGORY'].isin(FRESH_FOOD_CATEGORIES)].copy()
    
    df_filtered['SALES'] = df_filtered['SALES'].fillna(0)
    df_filtered['FECHA'] = pd.to_datetime(df_filtered['FECHA'], format='%d/%m/%Y', errors='coerce')
    df_filtered.dropna(subset=['FECHA'], inplace=True)
    
    # Validar pasajeros
    df_filtered['PASSENGERS'] = pd.to_numeric(df_filtered['PASSENGERS'], errors='coerce').fillna(0)
    df_filtered = df_filtered[df_filtered['PASSENGERS'] > 0]
    
    # CALCULAR DURACIÓN DEL VUELO
    try:
        df_filtered['DEPARTUTE LOCAL TIME'] = pd.to_datetime(
            df_filtered['DEPARTUTE LOCAL TIME'].apply(
                lambda x: f"2025-01-01 {x.split(' ')[1] if isinstance(x, str) and ' ' in x else '00:00:00'}"
            ), 
            errors='coerce'
        )
        df_filtered['ARRIVAL LOCAL TIME'] = pd.to_datetime(
            df_filtered['ARRIVAL LOCAL TIME'].apply(
                lambda x: f"2025-01-01 {x.split(' ')[1] if isinstance(x, str) and ' ' in x else '00:00:00'}"
            ), 
            errors='coerce'
        )
        
        df_filtered['Duration'] = (df_filtered['ARRIVAL LOCAL TIME'] - df_filtered['DEPARTUTE LOCAL TIME']).dt.total_seconds() / 3600
        df_filtered.loc[df_filtered['Duration'] < 0, 'Duration'] += 24
        df_filtered['Duration_Category'] = df_filtered['Duration'].apply(categorize_duration)
    except Exception as e:
        logger.warning(f"Error calculando duración: {e}. Usando valores por defecto.")
        df_filtered['Duration_Category'] = 'Medium-Haul (1.5 Meals)'
        df_filtered['Duration'] = 5.0
    
    # Asignación de Aerolínea Sintética (si no existe)
    if 'AIRLINE' not in df_filtered.columns or df_filtered['AIRLINE'].isna().all():
        np.random.seed(42)
        airlines = ['GateGroup Airlines', 'Alpha Air', 'Bravo Jet']
        df_filtered['AIRLINE'] = np.random.choice(airlines, size=len(df_filtered), p=[0.70, 0.20, 0.10])
    
    # Agregar por vuelo
    df_aggregated = df_filtered.groupby('FLIGHT KEY').agg(
        Total_Fresh_Food_Sales=('SALES', 'sum'),
        PASSENGERS=('PASSENGERS', 'first'),
        FECHA=('FECHA', 'first'),
        ORIGEN=('ORIGEN', 'first'),
        DESTINO=('DESTINO', 'first'),
        AIRLINE=('AIRLINE', 'first'),
        Duration_Category=('Duration_Category', 'first'),
        Duration=('Duration', 'first')
    ).reset_index()
    
    # Calcular comidas esperadas (TARGET CORRECTO)
    df_aggregated['Expected_Meals'] = df_aggregated.apply(
        lambda row: calculate_expected_meals(row['PASSENGERS'], row['Duration_Category']),
        axis=1
    )
    
    df_aggregated.rename(columns={'FECHA': 'date'}, inplace=True)
    df_aggregated = create_time_features(df_aggregated)
    
    # Rellenar valores faltantes
    df_aggregated['ORIGEN'] = df_aggregated['ORIGEN'].fillna('UNKNOWN')
    df_aggregated['DESTINO'] = df_aggregated['DESTINO'].fillna('UNKNOWN')
    
    # NUEVO: Mapeo de Origen (IATA) a País (Región)
    df_aggregated['Country'] = df_aggregated['ORIGEN'].map(IATA_TO_COUNTRY_MAPPING).fillna('Other/Unknown')
    
    # Codificación y Guardado de Encoders
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    le_origin = LabelEncoder()
    df_aggregated['ORIGEN_Code'] = le_origin.fit_transform(df_aggregated['ORIGEN'])
    
    le_destino = LabelEncoder()
    df_aggregated['DESTINO_Code'] = le_destino.fit_transform(df_aggregated['DESTINO'])
    
    le_airline = LabelEncoder()
    df_aggregated['AIRLINE_Code'] = le_airline.fit_transform(df_aggregated['AIRLINE'])
    
    le_duration = LabelEncoder()
    df_aggregated['Duration_Code'] = le_duration.fit_transform(df_aggregated['Duration_Category'])
    
    # Guardar encoders
    joblib.dump(le_origin, MODEL_DIR / 'le_origin.joblib')
    joblib.dump(le_destino, MODEL_DIR / 'le_destino.joblib')
    joblib.dump(le_airline, MODEL_DIR / 'le_airline.joblib')
    joblib.dump(le_duration, MODEL_DIR / 'le_duration.joblib')
    
    # Guardar también diccionarios inversos para el dashboard
    encoder_mappings = {
        'ORIGEN': dict(zip(df_aggregated['ORIGEN_Code'], df_aggregated['ORIGEN'])),
        'DESTINO': dict(zip(df_aggregated['DESTINO_Code'], df_aggregated['DESTINO'])),
        'AIRLINE': dict(zip(df_aggregated['AIRLINE_Code'], df_aggregated['AIRLINE'])),
        'Duration': dict(zip(df_aggregated['Duration_Code'], df_aggregated['Duration_Category'])),
        # Guardamos el mapeo de País (el dashboard lo usará)
        'Country': {iata: country for iata, country in IATA_TO_COUNTRY_MAPPING.items() if iata in df_aggregated['ORIGEN'].unique()}
    }
    joblib.dump(encoder_mappings, MODEL_DIR / 'encoder_mappings.joblib')
    
    logger.info(f"Encoders guardados en: {MODEL_DIR}")
    
    # Guardar todo incluyendo información legible
    columns_to_keep = [
        'FLIGHT KEY', 'date', 'AIRLINE', 'ORIGEN', 'DESTINO', 'Country',
        'PASSENGERS', 'Duration_Category', 'Duration',
        'Expected_Meals', 'Total_Fresh_Food_Sales',
        'ORIGEN_Code', 'DESTINO_Code', 'AIRLINE_Code', 'Duration_Code',
        'day_of_week', 'month', 'day_of_year'
    ]
    
    df_processed = df_aggregated[columns_to_keep]
    logger.info(f"Fresh Food procesado: {len(df_processed)} vuelos únicos")
    return df_processed


def main():
    """Ejecuta el preprocesamiento completo"""
    logger.info("=== INICIANDO PREPROCESAMIENTO ===")
    
    # Crear directorios si no existen
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    
    # Procesar Planta 1
    try:
        # Asumiendo que PLANT_1_RAW_FILE no existe y se debe generar el mock.
        # En una ejecución real, esto procesaría el archivo si existiera.
        # df_p1 = process_plant_data(PLANT_1_RAW_FILE)
        # df_p1.to_csv(PLANT_1_OUTPUT, index=False)
        # logger.info(f"✓ Planta 1 guardada en: {PLANT_1_OUTPUT}")
        logger.info("Saltando procesamiento de Planta 1 (archivo RAW no disponible/no necesario para este cambio).")
    except Exception as e:
        logger.error(f"✗ Error procesando Planta 1: {e}")
    
    # Procesar Fresh Food
    try:
        # Se asume que el archivo 'result_hack 3.2 REDUCED A.csv' existe.
        df_fresh = process_fresh_food_data(FRESH_FOOD_RAW_FILE)
        df_fresh.to_csv(FRESH_FOOD_OUTPUT, index=False)
        logger.info(f"✓ Fresh Food guardada en: {FRESH_FOOD_OUTPUT}")
    except Exception as e:
        logger.error(f"✗ Error procesando Fresh Food: {e}")
    
    logger.info("=== PREPROCESAMIENTO COMPLETADO ===")


if __name__ == "__main__":
    main()