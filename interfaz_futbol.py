"""
Etapa 5: Interfaz gráfica - Predicción de resultados de fútbol
Requiere en la misma carpeta: modelo_ganador.pkl (Etapas 3-4) y dataset_futbol_procesado.csv (Etapa 2).
Ejecutar: python interfaz_futbol.py
"""
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd

paquete = joblib.load('modelo_ganador.pkl')
modelo, atributos, nombre_modelo = paquete['modelo'], paquete['atributos'], paquete['nombre']

df = pd.read_csv('dataset_futbol_procesado.csv', parse_dates=['Date'])
df = df.sort_values(by=['Date', 'Div'], kind='stable').reset_index(drop=True)
METRICAS = [c[len('Home_'):] for c in atributos if c.startswith('Home_')]

filas = []
for lado, col_equipo in (('Home', 'HomeTeam'), ('Away', 'AwayTeam')):
    parte = df[['Date', 'Div', col_equipo] + [f'{lado}_{m}' for m in METRICAS]].copy()
    parte.columns = ['Date', 'Div', 'Equipo'] + METRICAS
    filas.append(parte)
ultimos = pd.concat(filas).sort_values('Date').groupby('Equipo').tail(1).set_index('Equipo')
EQUIPOS = sorted(ultimos.index)
TEXTO = {0: 'VICTORIA LOCAL', 1: 'EMPATE', 2: 'VICTORIA VISITANTE'}

def vector_partido(local, visita):
    """16 atributos en el mismo orden del entrenamiento: 8 del local + 8 del visitante."""
    valores = {f'Home_{m}': ultimos.at[local, m] for m in METRICAS}
    valores.update({f'Away_{m}': ultimos.at[visita, m] for m in METRICAS})
    return pd.DataFrame([valores])[atributos]

def predecir():
    local, visita = combo_local.get(), combo_visita.get()
    if not local or not visita:
        messagebox.showwarning('Atención', 'Selecciona ambos equipos.')
        return
    if local not in EQUIPOS or visita not in EQUIPOS:
        messagebox.showwarning('Atención', 'Selecciona un equipo válido de la lista.')
        return
    if local == visita:
        messagebox.showwarning('Atención', 'El equipo local y el visitante deben ser distintos.')
        return

    x = vector_partido(local, visita)
    clase = int(modelo.predict(x)[0])
    texto = f'{TEXTO[clase]}'
    if clase == 0:
        texto += f'\n({local})'
    elif clase == 2:
        texto += f'\n({visita})'
    lbl_resultado.config(text=texto)

    if hasattr(modelo, 'predict_proba'):
        p = modelo.predict_proba(x)[0] * 100
        lbl_prob.config(text=f'Probabilidades:  Local {p[0]:.1f} %  |  Empate {p[1]:.1f} %  |  Visita {p[2]:.1f} %')
    else:
        lbl_prob.config(text='')
    lbl_datos.config(text=f'Racha de {local}: hasta {ultimos.at[local, "Date"]:%d/%m/%Y} ({ultimos.at[local, "Div"]})   '
                          f'Racha de {visita}: hasta {ultimos.at[visita, "Date"]:%d/%m/%Y} ({ultimos.at[visita, "Div"]})')

def buscar_equipo(event, combo):
    """Filtra la lista de equipos mientras el usuario escribe."""
    valor = combo.get()
    if valor == '':
        combo['values'] = EQUIPOS
    else:
        datos_filtrados = [item for item in EQUIPOS if valor.lower() in item.lower()]
        combo['values'] = datos_filtrados

root = tk.Tk()
root.title('Predictor de Partidos de Fútbol - Machine Learning')
root.geometry('620x380')
root.resizable(False, False)

tk.Label(root, text='Predicción de Resultados de Fútbol', font=('Arial', 15, 'bold')).pack(pady=(15, 2))
tk.Label(root, text=f'Modelo: {nombre_modelo.replace("_", " ")}', font=('Arial', 9), fg='#555555').pack()

marco = tk.Frame(root)
marco.pack(pady=12)

tk.Label(marco, text='Equipo Local:', font=('Arial', 10)).grid(row=0, column=0, padx=10, pady=5, sticky='e')
combo_local = ttk.Combobox(marco, values=EQUIPOS, width=28)
combo_local.grid(row=0, column=1, padx=10, pady=5)
combo_local.bind('<KeyRelease>', lambda e: buscar_equipo(e, combo_local))

tk.Label(marco, text='Equipo Visitante:', font=('Arial', 10)).grid(row=1, column=0, padx=10, pady=5, sticky='e')
combo_visita = ttk.Combobox(marco, values=EQUIPOS, width=28)
combo_visita.grid(row=1, column=1, padx=10, pady=5)
combo_visita.bind('<KeyRelease>', lambda e: buscar_equipo(e, combo_visita))

tk.Button(root, text='Predecir', font=('Arial', 11, 'bold'), bg='#1f77b4', fg='white',
          width=14, command=predecir).pack(pady=8)
lbl_resultado = tk.Label(root, text='Selecciona dos equipos y presiona Predecir',
                         font=('Arial', 13, 'bold'), fg='#1a5276')
lbl_resultado.pack(pady=6)
lbl_prob = tk.Label(root, text='', font=('Arial', 10))
lbl_prob.pack()
lbl_datos = tk.Label(root, text='', font=('Arial', 8), fg='#777777', wraplength=580)
lbl_datos.pack(pady=8)

if __name__ == '__main__':
    root.mainloop()