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

# --- RUTAS DE CONFIGURACIÓN ---
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
FRESH_FOOD_FILE = DATA_DIR / 'processed_fresh_food.csv'

MODEL_DIR.mkdir(exist_ok=True)


def train_and_save_consumo_model(df, features, target_col, model_name):
    """
    Entrena modelo MICRO para predicción de comidas
    Usa split temporal para evitar data leakage
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Entrenando modelo MICRO: {target_col}")
    logger.info(f"{'='*60}")
    
    # Ordenar por fecha para split temporal
    df_clean = df.dropna(subset=features + [target_col]).copy()
    df_clean = df_clean.sort_values('date').reset_index(drop=True)
    
    # Split temporal: 80% train, 20% test (más reciente)
    test_size = int(len(df_clean) * 0.20)
    
    X = df_clean[features]
    y = df_clean[target_col]
    
    X_train = X[:-test_size]
    y_train = y[:-test_size]
    X_test = X[-test_size:]
    y_test = y[-test_size:]
    
    logger.info(f"Datos de entrenamiento: {len(X_train)} registros")
    logger.info(f"Datos de prueba: {len(X_test)} registros")
    
    # Modelo optimizado
    model = HistGradientBoostingRegressor(
        max_iter=500,
        max_depth=15,
        learning_rate=0.08,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predicciones
    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0)  # No negativas
    
    # Métricas
    mae = mean_absolute_error(y_test, predictions)
    
    non_zero_mask = y_test != 0
    if non_zero_mask.sum() > 0:
        mape = mean_absolute_percentage_error(y_test[non_zero_mask], predictions[non_zero_mask])
    else:
        mape = 0.0
    
    logger.info(f"\n{'─'*60}")
    logger.info(f"RESULTADOS DEL MODELO")
    logger.info(f"{'─'*60}")
    logger.info(f"MAE (Error Absoluto Medio): {mae:.2f} comidas")
    logger.info(f"MAPE: {mape * 100:.2f}%")
    
    # VALIDACIÓN CRÍTICA DE MÉTRICAS
    if mape < 0.01:  # Menos de 1%
        logger.warning("=" * 60)
        logger.warning("⚠️ ALERTA: MAPE SOSPECHOSAMENTE BAJO (<1%)")
        logger.warning("Posibles causas:")
        logger.warning("  1. Data leakage (el modelo 'vio' el futuro)")
        logger.warning("  2. Target incorrecto (predice algo que ya conoce)")
        logger.warning("  3. Overfitting extremo")
        logger.warning("")
        logger.warning("ACCIÓN REQUERIDA:")
        logger.warning("  - Verificar que el target sea 'Expected_Meals'")
        logger.warning("  - Verificar split temporal (no aleatorio)")
        logger.warning("  - Verificar que no haya features del futuro")
        logger.warning("=" * 60)
    
    # Análisis de distribución de errores
    errors = np.abs(y_test - predictions)
    relative_errors = errors / y_test
    
    logger.info(f"\nDistribución de errores absolutos:")
    logger.info(f"  - Error mínimo: {errors.min():.2f} comidas")
    logger.info(f"  - Error máximo: {errors.max():.2f} comidas")
    logger.info(f"  - Error mediana: {np.median(errors):.2f} comidas")
    logger.info(f"  - Error promedio: {errors.mean():.2f} comidas")
    logger.info(f"  - Percentil 90: {np.percentile(errors, 90):.2f} comidas")
    
    logger.info(f"\nDistribución de errores relativos:")
    logger.info(f"  - Error relativo promedio: {relative_errors.mean()*100:.2f}%")
    logger.info(f"  - Error relativo mediana: {np.median(relative_errors)*100:.2f}%")
    
    # Evaluar calidad del modelo
    logger.info(f"\n{'─'*60}")
    logger.info("EVALUACIÓN DE CALIDAD")
    logger.info(f"{'─'*60}")
    
    if mape < 0.05:
        logger.info("✓✓✓ EXCELENTE: MAPE < 5%")
    elif mape < 0.10:
        logger.info("✓✓ MUY BUENO: MAPE < 10%")
    elif mape < 0.15:
        logger.info("✓ BUENO: MAPE < 15%")
    elif mape < 0.20:
        logger.info("⚠ ACEPTABLE: MAPE < 20% (puede mejorar)")
    else:
        logger.warning("✗ NECESITA MEJORA: MAPE > 20%")
    
    # Análisis de casos extremos
    large_errors = errors > (mae * 2)
    if large_errors.sum() > 0:
        pct_large = (large_errors.sum() / len(errors)) * 100
        logger.warning(f"\n⚠ {pct_large:.1f}% de predicciones tienen error > 2×MAE")
        logger.warning(f"  Revisar estos {large_errors.sum()} casos manualmente")
    
    # Guardar modelo con metadata
    model_data = {
        'model': model,
        'features': features,
        'target': target_col,
        'metrics': {
            'mae': float(mae),
            'mape': float(mape)
        },
        'train_size': len(X_train),
        'test_size': len(X_test)
    }
    
    model_path = MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(model_data, model_path)
    logger.info(f"\n✓ Modelo guardado en: {model_path}")
    
    return mape


def main():
    logger.info("\n" + "="*60)
    logger.info("ENTRENAMIENTO DE MODELO MICRO (Predicción de Comidas)")
    logger.info("="*60 + "\n")
    
    try:
        df_fresh = pd.read_csv(FRESH_FOOD_FILE)
        logger.info(f"Datos cargados: {len(df_fresh)} registros")
    
        
        df_fresh['date'] = pd.to_datetime(df_fresh['date'])
        
    except FileNotFoundError:
        logger.error(f"✗ Error: No se encontró {FRESH_FOOD_FILE}")
        logger.error("   Ejecuta 'preprocessing.py' primero.")
        return
    except Exception as e:
        logger.error(f"✗ Error cargando datos: {e}")
        return
    
    # Features para el modelo (SIN Duration_Code que causaba problemas)
    fresh_food_features = [
        'PASSENGERS', 
        'ORIGEN_Code', 
        'DESTINO_Code', 
        'day_of_week', 
        'month', 
        'day_of_year',
        'Duration_Code'
    ]
    
    # Verificar que Expected_Meals existe y tiene valores razonables
    if 'Expected_Meals' not in df_fresh.columns:
        logger.error("✗ Columna 'Expected_Meals' no encontrada!")
        logger.error("   Ejecuta preprocessing.py de nuevo")
        return
    
    # Validar datos
    logger.info(f"\nValidacion de datos:")
    logger.info(f"  - Total registros: {len(df_fresh)}")
    logger.info(f"  - Expected_Meals min: {df_fresh['Expected_Meals'].min()}")
    logger.info(f"  - Expected_Meals max: {df_fresh['Expected_Meals'].max()}")
    logger.info(f"  - Expected_Meals promedio: {df_fresh['Expected_Meals'].mean():.1f}")
    
    # Verificar ratio comidas/pasajeros
    df_fresh['_ratio'] = df_fresh['Expected_Meals'] / df_fresh['PASSENGERS']
    logger.info(f"  - Ratio comidas/pasajeros promedio: {df_fresh['_ratio'].mean():.2f}")
    
    if df_fresh['_ratio'].mean() < 0.5:
        logger.warning("⚠ ADVERTENCIA: Ratio muy bajo - verifica preprocessing.py")
    
    # Entrenar modelo con Expected_Meals como target
    train_and_save_consumo_model(
        df=df_fresh,
        features=fresh_food_features,
        target_col='Expected_Meals',
        model_name='micro_fresh_food_model'
    )
    
    logger.info("\n" + "="*60)
    logger.info("ENTRENAMIENTO COMPLETADO")
    logger.info("="*60)


if __name__ == "__main__":
    main()