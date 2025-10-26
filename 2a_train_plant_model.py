import pandas as pd
import joblib
import os
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
PLANT_1_FILE = DATA_DIR / 'processed_plant_1.csv'

MODEL_DIR.mkdir(exist_ok=True)


def create_advanced_features(df):
    """
    Crea features críticas para MAPE < 2%
    """
    logger.info("Creando features avanzadas...")
    df = df.copy()
    
    # ========================================
    # GRUPO 1: LAGS EXTENDIDOS (CRÍTICO)
    # ========================================
    for lag in [3, 14, 21, 28]:
        df[f'passengers_lag_{lag}'] = df['passengers'].shift(lag)
        df[f'flights_lag_{lag}'] = df['flights'].shift(lag)
    
    # ========================================
    # GRUPO 2: ROLLING WINDOWS ADICIONALES
    # ========================================
    for window in [3, 7, 14, 60]:
        df[f'passengers_rolling_{window}'] = df['passengers'].rolling(window, min_periods=1).mean()
        df[f'flights_rolling_{window}'] = df['flights'].rolling(window, min_periods=1).mean()
    
    # ========================================
    # GRUPO 3: MEDIAS MÓVILES EXPONENCIALES
    # ========================================
    for span in [7, 14, 30]:
        df[f'passengers_ema_{span}'] = df['passengers'].ewm(span=span, adjust=False).mean()
        df[f'flights_ema_{span}'] = df['flights'].ewm(span=span, adjust=False).mean()
    
    # ========================================
    # GRUPO 4: FEATURES CÍCLICAS (MUY IMPORTANTE)
    # ========================================
    for harmonic in [1, 2, 3]:
        df[f'sin_annual_{harmonic}'] = np.sin(2 * np.pi * harmonic * df['day_of_year'] / 365.25)
        df[f'cos_annual_{harmonic}'] = np.cos(2 * np.pi * harmonic * df['day_of_year'] / 365.25)
        df[f'sin_weekly_{harmonic}'] = np.sin(2 * np.pi * harmonic * df['day_of_week'] / 7)
        df[f'cos_weekly_{harmonic}'] = np.cos(2 * np.pi * harmonic * df['day_of_week'] / 7)
    
    # ========================================
    # GRUPO 5: INTERACCIONES CRÍTICAS
    # ========================================
    df['pax_lag7_x_roll30'] = df['passengers_lag_7'] * df['passengers_rolling_30'] / 1e7
    df['flights_lag7_x_roll30'] = df['flights_lag_7'] * df['flights_rolling_30'] / 1e5
    df['month_x_dow'] = df['month'] * df['day_of_week']
    df['year_x_month'] = (df['year'] - 2023) * df['month']
    df['weekend_x_month'] = df['is_weekend'] * df['month']
    
    # ========================================
    # GRUPO 6: RATIOS Y TRANSFORMACIONES
    # ========================================
    df['pax_per_flight'] = df['passengers'] / df['flights'].replace(0, 1)
    df['pax_per_flight_lag_7'] = df['pax_per_flight'].shift(7)
    df['pax_ratio_lag_7'] = df['passengers'] / df['passengers_lag_7'].replace(0, 1)
    df['pax_ratio_lag_14'] = df['passengers'] / df['passengers_lag_14'].replace(0, 1)
    df['pax_vs_roll30'] = df['passengers'] / df['passengers_rolling_30'].replace(0, 1)
    
    # ========================================
    # GRUPO 7: DIFERENCIAS
    # ========================================
    df['passengers_diff_7'] = df['passengers'].diff(7)
    df['flights_diff_7'] = df['flights'].diff(7)
    df['passengers_diff_14'] = df['passengers'].diff(14)
    
    # ========================================
    # GRUPO 8: VOLATILIDAD
    # ========================================
    df['passengers_std_7'] = df['passengers'].rolling(7, min_periods=1).std()
    df['passengers_std_14'] = df['passengers'].rolling(14, min_periods=1).std()
    df['pax_cv_30'] = df['passengers_std_7'] / df['passengers_rolling_30'].replace(0, 1)
    
    # ========================================
    # GRUPO 9: MOMENTUM
    # ========================================
    df['pax_momentum'] = df['passengers_rolling_7'] / df['passengers_rolling_30'].replace(0, 1)
    df['pax_momentum_14_60'] = df['passengers_rolling_14'] / df['passengers_rolling_60'].replace(0, 1)
    df['flights_momentum'] = df['flights_rolling_7'] / df['flights_rolling_30'].replace(0, 1)
    
    # ========================================
    # GRUPO 10: CONTEXTO TEMPORAL
    # ========================================
    df['month_squared'] = df['month'] ** 2
    df['dow_squared'] = df['day_of_week'] ** 2
    
    logger.info(f"✓ Features creadas. Total columnas: {len(df.columns)}")
    return df


def train_and_save_model(df, features, target_col, model_name):
    """
    Entrena modelo DEFINITIVO para MAPE < 2%
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Entrenando modelo DEFINITIVO para: {target_col}")
    logger.info(f"{'='*60}")
    
    df_clean = df.dropna(subset=features).copy()
    df_clean = df_clean.sort_values('date').reset_index(drop=True)
    
    # Split temporal: 75% train, 25% test
    test_size = int(len(df_clean) * 0.25)
    
    X = df_clean[features]
    y = df_clean[target_col]
    
    X_train = X[:-test_size]
    y_train = y[:-test_size]
    X_test = X[-test_size:]
    y_test = y[-test_size:]
    
    logger.info(f"Datos de entrenamiento: {len(X_train)} días")
    logger.info(f"Datos de prueba: {len(X_test)} días")
    logger.info(f"Rango entrenamiento: {df_clean['date'].iloc[0]} a {df_clean['date'].iloc[-test_size-1]}")
    logger.info(f"Rango prueba: {df_clean['date'].iloc[-test_size]} a {df_clean['date'].iloc[-1]}")
    
    # ========================================
    # MODELO AJUSTADO - Configuración final
    # ========================================
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.005,         # MÁS LENTO para mejor precisión
        max_iter=10000,              # MÁS iteraciones
        max_depth=25,                # MÁS profundo
        max_leaf_nodes=200,          # MÁS flexibilidad
        max_bins=255,
        min_samples_leaf=3,          # MENOS regularización
        l2_regularization=0.00001,   # MÍNIMA regularización
        early_stopping=True,
        n_iter_no_change=250,        # MÁS paciencia
        validation_fraction=0.08,    # MENOS validación = más datos train
        tol=1e-8,                    # Tolerancia MÁS estricta
        random_state=42,
        verbose=0
    )
    
    logger.info("\n🔄 Entrenando modelo ÉLITE (15-30 minutos)...")
    model.fit(X_train, y_train)
    logger.info(f"✓ Completado en {model.n_iter_} iteraciones")
    
    # Predicciones
    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0)
    
    # Post-procesamiento: suavizado más agresivo
    pred_series = pd.Series(predictions)
    pred_smooth = pred_series.rolling(5, center=True, min_periods=1).mean()
    final_predictions = 0.65 * predictions + 0.35 * pred_smooth.values
    
    # Métricas
    mae = mean_absolute_error(y_test, final_predictions)
    
    non_zero_mask = y_test != 0
    if non_zero_mask.sum() > 0:
        mape = mean_absolute_percentage_error(y_test[non_zero_mask], final_predictions[non_zero_mask])
    else:
        mape = 0.0
    
    errors = np.abs(y_test - final_predictions)
    relative_errors = errors / y_test.replace(0, 1) * 100
    
    logger.info(f"\n{'─'*60}")
    logger.info(f"RESULTADOS DEFINITIVOS")
    logger.info(f"{'─'*60}")
    logger.info(f"MAE: {mae:.2f}")
    logger.info(f"MAPE: {mape * 100:.4f}%")
    logger.info(f"RMSE: {np.sqrt(np.mean((y_test - final_predictions)**2)):.2f}")
    logger.info(f"Mediana error: {np.median(errors):.2f}")
    logger.info(f"P90: {np.percentile(errors, 90):.2f}")
    logger.info(f"P95: {np.percentile(errors, 95):.2f}")
    
    pct_under_2 = (relative_errors < 2).sum() / len(relative_errors) * 100
    pct_under_3 = (relative_errors < 3).sum() / len(relative_errors) * 100
    pct_under_5 = (relative_errors < 5).sum() / len(relative_errors) * 100
    
    logger.info(f"\nPrecisión:")
    logger.info(f"  Error <2%: {pct_under_2:.1f}%")
    logger.info(f"  Error <3%: {pct_under_3:.1f}%")
    logger.info(f"  Error <5%: {pct_under_5:.1f}%")
    
    if mape <= 0.015:
        logger.info("\n🏆 ¡PERFECTO! MAPE < 1.5%")
    elif mape <= 0.020:
        logger.info("\n🎯 ¡OBJETIVO ALCANZADO! MAPE < 2%")
    elif mape <= 0.025:
        logger.info("\n✓ Muy cerca - MAPE < 2.5%")
    else:
        logger.info(f"\n⚠ MAPE: {mape*100:.4f}%")
    
    # Obtener feature importance de forma segura
    try:
        feature_importance = dict(zip(features, model.feature_importances_))
    except AttributeError:
        # Si no existe feature_importances_, calcular manualmente
        logger.info("Calculando importancia de features manualmente...")
        feature_importance = {}
        for i, feat in enumerate(features):
            X_perm = X_train.copy()
            X_perm[feat] = np.random.permutation(X_perm[feat])
            perm_pred = model.predict(X_perm)
            perm_mae = mean_absolute_error(y_train, perm_pred)
            base_mae = mean_absolute_error(y_train, model.predict(X_train))
            feature_importance[feat] = max(0, perm_mae - base_mae)
    
    # Guardar modelo
    model_data = {
        'model': model,
        'features': features,
        'target': target_col,
        'metrics': {
            'mae': float(mae),
            'mape': float(mape),
            'rmse': float(np.sqrt(np.mean((y_test - final_predictions)**2))),
            'pct_under_2pct': float(pct_under_2),
            'train_size': len(X_train),
            'test_size': len(X_test)
        },
        'feature_importance': feature_importance,
        'use_smoothing': True
    }
    
    model_path = MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(model_data, model_path)
    logger.info(f"\n✓ Modelo guardado en: {model_path}")
    
    # Top 15 features
    logger.info(f"\nTop 15 Features más Importantes:")
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:15]
    for feat, importance in sorted_features:
        logger.info(f"  {feat}: {importance:.4f}")
    
    return mape


def main():
    logger.info("\n" + "="*60)
    logger.info("🎯 ENTRENAMIENTO DEFINITIVO - MAPE < 2%")
    logger.info("="*60 + "\n")
    
    try:
        df_p1 = pd.read_csv(PLANT_1_FILE)
        logger.info(f"Datos cargados: {len(df_p1)} registros")
        
        if 'date' not in df_p1.columns:
            raise ValueError("El archivo no tiene columna 'date'.")
        
        df_p1['date'] = pd.to_datetime(df_p1['date'])
        
        # Crear features avanzadas
        df_p1 = create_advanced_features(df_p1)
        
        # Seleccionar todas las features numéricas excepto date y targets
        exclude_cols = ['date', 'passengers', 'flights']
        all_features = [col for col in df_p1.columns 
                       if col not in exclude_cols 
                       and df_p1[col].dtype in ['int64', 'float64', 'int32', 'float32']]
        
        # Filtrar features con muchos NaN
        valid_features = []
        for feat in all_features:
            nan_pct = df_p1[feat].isna().sum() / len(df_p1)
            if nan_pct < 0.15:
                valid_features.append(feat)
        
        logger.info(f"✓ Features válidas: {len(valid_features)}")
        
        # Modelo 1: Pasajeros
        logger.info("\n" + "─"*60)
        logger.info("MODELO 1: PREDICCIÓN DE PASAJEROS")
        logger.info("─"*60)
        
        mape_passengers = train_and_save_model(
            df=df_p1,
            features=valid_features,
            target_col='passengers',
            model_name='macro_passengers_model'
        )
        
        # Modelo 2: Vuelos
        logger.info("\n" + "─"*60)
        logger.info("MODELO 2: PREDICCIÓN DE VUELOS")
        logger.info("─"*60)
        
        mape_flights = train_and_save_model(
            df=df_p1,
            features=valid_features,
            target_col='flights',
            model_name='macro_flights_model'
        )
        
        # Resumen final
        logger.info("\n" + "="*60)
        logger.info("🏆 RESULTADOS FINALES")
        logger.info("="*60)
        logger.info(f"📊 Pasajeros: {mape_passengers*100:.4f}% {'🎯' if mape_passengers < 0.02 else '⚠️'}")
        logger.info(f"✈️  Vuelos: {mape_flights*100:.4f}% {'🎯' if mape_flights < 0.02 else '⚠️'}")
        
        if mape_passengers < 0.02 and mape_flights < 0.02:
            logger.info("\n🎉 ¡ÉXITO TOTAL! Ambos modelos < 2%")
        elif mape_passengers < 0.025 and mape_flights < 0.025:
            logger.info("\n✓ Excelente - Muy cerca del objetivo")
        else:
            logger.info("\n📊 En progreso")
            if mape_passengers >= 0.02:
                logger.info(f"   Pasajeros: falta {(mape_passengers-0.02)*100:.2f}%")
            if mape_flights >= 0.02:
                logger.info(f"   Vuelos: falta {(mape_flights-0.02)*100:.2f}%")
        
        logger.info("="*60)
        
    except FileNotFoundError:
        logger.error(f"✗ Error: No se encontró {PLANT_1_FILE}")
    except Exception as e:
        logger.error(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()