# Librerias necesarias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.proportion import proportions_ztest


# ------------------------------------------------------------------------------------------


# Cargar el dataset

df_logs_exp = pd.read_csv('logs_exp_us.csv', sep='\t') 


# Preparar el dataset para el análisis
# Cambiar el nombre de la columnas 
df_logs_exp.rename(columns={'EventName': 'event_name', 'DeviceIDHash': 'device_id_hash', 'EventTimestamp': 'event_timestamp', 'ExpId': 'exp_id'}, inplace=True)

df_logs_exp.info()

# Convertir la columna event_timestamp a tipo datetime
df_logs_exp['event_timestamp'] = pd.to_datetime(df_logs_exp['event_timestamp'], unit='s')

# Separar la fecha y la hora en columnas diferentes
df_logs_exp['event_date'] = df_logs_exp['event_timestamp'].dt.date # extraer la fecha

# Convertir la columna event_date a tipo datetime
df_logs_exp['event_date'] = pd.to_datetime(df_logs_exp['event_date'])


df_logs_exp.info()



# ------------------------------------------------------------------------------------------



# Paso 3. Estudiar y comprobar los datos

# ¿Cuántos eventos hay en los registros?
# Se cuentan los eventos únicos
eventos_unicos = df_logs_exp['event_name'].nunique()
print(f'Número de eventos únicos: {eventos_unicos}')
# Numemero total de eventos
total_eventos = df_logs_exp['event_name'].count()
print(f'Número total de eventos: {total_eventos}')

# Cuantos usuarios hay en los registros?
# Se cuentan los usuarios únicos
usuarios_unicos = df_logs_exp['device_id_hash'].nunique()
print(f'Número de usuarios únicos: {usuarios_unicos}')

# ¿Cuál es el promedio de eventos por usuario?
# Se calcula el promedio de eventos por usuario
promedio_eventos_por_usuario = total_eventos / usuarios_unicos
print(f'Promedio de eventos por usuario: {promedio_eventos_por_usuario}')

# Encontrar la fecha máxima y mínima.
# Se encuentra la fecha máxima y mínima
fecha_maxima = df_logs_exp['event_date'].max()
fecha_minima = df_logs_exp['event_date'].min()
print(f'Fecha máxima: {fecha_maxima}')
print(f'Fecha mínima: {fecha_minima}')

# Trazar un histograma por fecha 

df_logs_exp['event_date'].hist(bins=30)
plt.title('Histograma de eventos por fecha')
plt.xlabel('Fecha')
plt.ylabel('Número de eventos')
plt.xticks(rotation=45)
plt.show()

## En el histograma podemos observar que los datos comienzan a estar completos a partir del 2019-08-01, por lo que se puede considerar que los datos son válidos a partir de esa fecha.

# df_logs_exp excluyendo los eventos de la fecha 2019-08-01, por lo que se puede considerar que los datos son válidos a partir de esa fecha.
df_logs_exp_filtrado = df_logs_exp[df_logs_exp['event_date'] >= '2019-08-01']

# Contar nuevamente el total de eventos 
total_eventos_filtrado = df_logs_exp_filtrado['event_name'].count()
print(f'Número total de eventos filtrados: {total_eventos_filtrado}')
print(f'Número de eventos perdidos: {total_eventos - total_eventos_filtrado}')

# Contar nuevamente el número de usuarios únicos
usuarios_unicos_filtrado = df_logs_exp_filtrado['device_id_hash'].nunique()
print(f'Número de usuarios únicos filtrados: {usuarios_unicos_filtrado}')
print(f'Número de usuarios únicos perdidos: {usuarios_unicos - usuarios_unicos_filtrado}')


## Se pierde una pequeña fracción de eventos y usuarios únicos, por lo que se puede considerar que los datos son válidos a partir de esa fecha.

print(df_logs_exp_filtrado['exp_id'].unique())

## Contamos con tener los usuarios de los tres grupos experimentales 



# ------------------------------------------------------------------------------------------



# Paso 4. Estudiar el embudo de eventos

# Calcular la frecuencia de cada tipo de evento de mayor a menor
frecuencia_eventos = df_logs_exp_filtrado['event_name'].value_counts().reset_index()
print(frecuencia_eventos)

# Usuarios que realizaron cada una de estas acciones
usuarios_eventos = df_logs_exp_filtrado.groupby('event_name')['device_id_hash'].nunique().reset_index()
usuarios_eventos.rename(columns={'device_id_hash': 'usuarios_eventos'}, inplace=True)
print(usuarios_eventos)

# Calcular la proporcion de usuarios que realizaron la accion al menos una vez
usuarios_eventos['proporcion'] = usuarios_eventos['usuarios_eventos'] / usuarios_unicos_filtrado * 100
# Ordenar los eventos por la variante de proporcion de mayor a menor
usuarios_eventos = usuarios_eventos.sort_values(by='proporcion', ascending=False)
print(usuarios_eventos)

## Esto significa que el 98.47% de los usuarios del conjunto de datos vieron la pantalla principal al menos una vez.


# ¿En qué orden crees que ocurrieron las acciones? ¿Todas son parte de una sola secuencia? No es necesario tenerlas en cuenta al calcular el embudo.

## La secuencia de eventos es la siguiente:
# 1. Vieron la pantalla principal
# 2. Vieron la pantalla de ofertas
# 3. Vieron la pantalla del carrito 
# 4. Vieron la pantalla de pago
# 5. Vieron la pantalla de tutoríal (probablemente no es parte de la secuencia)


# Utiliza el embudo de eventos para encontrar la proporción de usuarios que pasan de una etapa a la siguiente. 

def construir_embudo_conversion(df, columna_evento, columna_usuario, secuencia_eventos):
    """
    Calcula un embudo de conversión a partir de una secuencia de eventos.

    Parámetros:
    - df: DataFrame con los registros de eventos.
    - columna_evento: nombre de la columna que indica el tipo de evento (por ejemplo, 'event_name').
    - columna_usuario: nombre de la columna con los IDs de usuario (por ejemplo, 'device_id_hash').
    - secuencia_eventos: lista ordenada con los eventos que componen el embudo.

    Retorna:
    - Un DataFrame con columnas:
        - 'de': evento de origen
        - 'a': evento de destino
        - 'usuarios_origen': cantidad de usuarios en el evento de origen
        - 'usuarios_destino': cantidad de usuarios en el evento destino
        - 'proporcion': proporción de conversión entre etapas
    """
    usuarios_evento = {
        evento: df[df[columna_evento] == evento][columna_usuario].nunique()
        for evento in secuencia_eventos
    }

    embudo_conversion = []
    for i in range(1, len(secuencia_eventos)):
        etapa_anterior = secuencia_eventos[i - 1]
        etapa_actual = secuencia_eventos[i]
        usuarios_anteriores = usuarios_evento[etapa_anterior]
        usuarios_actuales = usuarios_evento[etapa_actual]
        proporcion = usuarios_actuales / usuarios_anteriores if usuarios_anteriores != 0 else None
        embudo_conversion.append({
            'de': etapa_anterior,
            'a': etapa_actual,
            'usuarios_origen': usuarios_anteriores,
            'usuarios_destino': usuarios_actuales,
            'proporcion': proporcion
        })

    return pd.DataFrame(embudo_conversion)

embudo_df = construir_embudo_conversion(
    df=df_logs_exp_filtrado,
    columna_evento='event_name',
    columna_usuario='device_id_hash',
    secuencia_eventos=[
        "MainScreenAppear",
        "OffersScreenAppear",
        "CartScreenAppear",
        "PaymentScreenSuccessful"
    ]
)

# Mostrar el embudo de conversión
print(embudo_df)

# ¿En qué etapa pierdes más usuarios?
## MainScreenAppear → OffersScreenAppear Usuarios en MainScreenAppear: 7,419 Usuarios en OffersScreenAppear: 4,593 Proporción: ~61.9%

# ¿Qué porcentaje de usuarios hace todo el viaje desde su primer evento hasta el pago?
# Calcular el porcentaje de usuarios que completan el embudo

porcentaje_completado = (usuarios_eventos['usuarios_eventos'].iloc[3] / usuarios_unicos_filtrado) * 100
print(f'Porcentaje de usuarios que completan el embudo: {porcentaje_completado:.2f}%')


# ------------------------------------------------------------------------------------------



# Paso 5. Estudiar los resultados del experimento. 

# ¿Cuántos usuarios hay en cada grupo?
# Contar el número de usuarios únicos en cada grupo
usuarios_por_grupo = df_logs_exp_filtrado.groupby('exp_id')['device_id_hash'].nunique().reset_index()
# Renombrar las columnas
usuarios_por_grupo.rename(columns={'device_id_hash': 'usuarios_unicos', 'exp_id': 'grupos'}, inplace=True)
# Mostrar el número de usuarios únicos en cada grupo
print(usuarios_por_grupo)

# Extraer el valor de usuario unicos de cada grupo en un nuevo df
usuarios_246 = usuarios_por_grupo[usuarios_por_grupo['grupos'] == 246]['usuarios_unicos'].values[0]
usuarios_247 = usuarios_por_grupo[usuarios_por_grupo['grupos'] == 247]['usuarios_unicos'].values[0]
usuarios_248 = usuarios_por_grupo[usuarios_por_grupo['grupos'] == 248]['usuarios_unicos'].values[0]

# Obtener los usuarios que hicieron al menos un pago con grupo 
usuarios_pago = df_logs_exp_filtrado[df_logs_exp_filtrado['event_name'] == 'PaymentScreenSuccessful'].groupby('exp_id')['device_id_hash'].nunique().reset_index()
# Renombrar las columnas
usuarios_pago.rename(columns={'device_id_hash': 'usuarios_pago', 'exp_id': 'grupos'}, inplace=True)
# Extraer el valor de usuarios con pago de cada grupo 
usuarios_246_pago = usuarios_pago[usuarios_pago['grupos'] == 246]['usuarios_pago'].values[0]
usuarios_247_pago = usuarios_pago[usuarios_pago['grupos'] == 247]['usuarios_pago'].values[0]
usuarios_248_pago = usuarios_pago[usuarios_pago['grupos'] == 248]['usuarios_pago'].values[0]

# Realizar prueba Z 
alpha = 0.05
purchases = [usuarios_246_pago, usuarios_247_pago]
leads = [usuarios_246, usuarios_247]

# Realizar la prueba Z
stat, p_value = proportions_ztest(purchases, leads)

print(f"Valor p: {p_value}")
if (p_value < alpha):
    print("Rechazar la hipótesis nula: hay una diferencia significativa entre las proporciones")
else:
    print("No se pudo rechazar la hipótesis nula: no hay razón para pensar que las proporciones son diferentes")

## pregunta 4

def comparar_evento(df, evento, grupo1, grupo2, evento_col='event_name', usuario_col='device_id_hash', grupo_col='exp_id'):
    usuarios_grupo1 = set(df[df[grupo_col] == grupo1][usuario_col].unique())
    usuarios_grupo2 = set(df[df[grupo_col] == grupo2][usuario_col].unique())

    usuarios_evento_grupo1 = set(df[(df[grupo_col] == grupo1) & (df[evento_col] == evento)][usuario_col].unique())
    usuarios_evento_grupo2 = set(df[(df[grupo_col] == grupo2) & (df[evento_col] == evento)][usuario_col].unique())

    count1 = len(usuarios_evento_grupo1)
    count2 = len(usuarios_evento_grupo2)
    nobs1 = len(usuarios_grupo1)
    nobs2 = len(usuarios_grupo2)

    prop1 = count1 / nobs1 if nobs1 > 0 else 0
    prop2 = count2 / nobs2 if nobs2 > 0 else 0

    stat, p_value = proportions_ztest([count1, count2], [nobs1, nobs2])

    return {
        'evento': evento,
        'usuarios_grupo1': nobs1,
        'usuarios_grupo2': nobs2,
        'realizaron_evento_1': count1,
        'realizaron_evento_2': count2,
        'proporcion_1': prop1,
        'proporcion_2': prop2,
        'z': stat,
        'p_value': p_value
    }

# Obtener todos los eventos únicos
eventos_unicos = df_logs_exp_filtrado['event_name'].unique()

# Aplicar la función a cada evento
comparaciones = [comparar_evento(df_logs_exp_filtrado, e, 246, 247) for e in eventos_unicos]

# Convertir en DataFrame y ordenar por p-value
resultado_comparaciones = pd.DataFrame(comparaciones).sort_values(by='p_value')

# Mostrar resultado
print(resultado_comparaciones)



## pregunta5

comparacion_248_vs_246 = [comparar_evento(df_logs_exp_filtrado, e, 246, 248) for e in eventos_unicos]
comparacion_248_vs_247 = [comparar_evento(df_logs_exp_filtrado, e, 247, 248) for e in eventos_unicos]

resultado_comparaciones_248_246 = pd.DataFrame(comparacion_248_vs_246).sort_values(by='p_value')
# Cambiar el nombre de todas las columnas.  
resultado_comparaciones_248_246.rename(columns={'usuarios_grupo1': 'usuarios_246', 'usuarios_grupo2': 'usuarios_248', 'realizaron_evento_1': 'realizaron_evento_246', 'realizaron_evento_2': 'realizaron_evento_248', 'proporcion_1': 'proporcion_246', 'proporcion_2': 'proporcion_248'}, inplace=True)
resultado_comparaciones_248_247 = pd.DataFrame(comparacion_248_vs_247).sort_values(by='p_value')
# Cambiar el nombre de todas las columnas.
resultado_comparaciones_248_247.rename(columns={'usuarios_grupo1': 'usuarios_247', 'usuarios_grupo2': 'usuarios_248', 'realizaron_evento_1': 'realizaron_evento_247', 'realizaron_evento_2': 'realizaron_evento_248', 'proporcion_1': 'proporcion_247', 'proporcion_2': 'proporcion_248'}, inplace=True)
print(f'Resultados de grupo 248 vs 246: {resultado_comparaciones_248_246}')
print(f'Resultados de grupo 248 vs 247: {resultado_comparaciones_248_247}') 