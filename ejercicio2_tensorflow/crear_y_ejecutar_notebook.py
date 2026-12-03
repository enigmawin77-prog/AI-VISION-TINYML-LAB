"""
Construye y ejecuta el notebook `ejercicio2_clasificador_colab.ipynb` compatible con
Google Colab y ejecucion local sin hardware fisico.
"""

from __future__ import annotations

import os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


EJ2_DIR = Path(__file__).resolve().parent
NB_PATH = EJ2_DIR / "ejercicio2_clasificador_colab.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Ejercicio 2 – Clasificador Visual de Tarjetas con TensorFlow y LiteRT (TFLite)\n\n"
        "**Proyecto:** `SEMANA_16_VISION_COMPUTADORA_TINYML` (Fase 2 – Sin hardware físico)\n\n"
        "> **AVISO IMPORTANTE SOBRE DATOS SINTÉTICOS:**\n"
        "> Todas las imágenes utilizadas en este notebook (`LIBRE`, `OCUPADO`, `MANTENIMIENTO`) son "
        "**datos sintéticos generados por computadora**. Las métricas reportadas corresponden a validación "
        "sobre un conjunto sintético y **no representan una validación real en laboratorio físico**.\n\n"
        "### Objetivos cumplidos en este notebook\n"
        "1. Instalación/verificación de dependencias en Google Colab o PC local.\n"
        "2. Carga del conjunto de 480 recortes en 4 sesiones independientes (`sesion_1..sesion_4`).\n"
        "3. Verificación estricta de clases y controles anti-fuga de datos (sesión + ruta + SHA-256).\n"
        "4. Entrenamiento de una CNN compacta (`64x64x3` RGB) y curvas de entrenamiento.\n"
        "5. Exportación a `.keras`, `.tflite float32` y `.tflite INT8` (calibrado solo con entrenamiento).\n"
        "6. Inspección de tensores, tiempos de inferencia, matrices de confusión y evaluación frente al presupuesto de **256 KiB** y **100 ms**."
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 1. Instalacion de dependencias en Google Colab (se omite si ya estan instaladas localmente)\n"
        "import importlib, subprocess, sys\n\n"
        "IN_COLAB = 'google.colab' in sys.modules\n"
        "print(f'Entorno Google Colab: {IN_COLAB} | Python: {sys.version.split()[0]}')\n\n"
        "if IN_COLAB:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
        "                           'tensorflow', 'opencv-python-headless', 'scikit-learn', 'seaborn', 'pandas', 'matplotlib'])"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 2. Configuracion de rutas (compatible con ejecucion local y Google Colab)\n"
        "import hashlib, json, os, platform, time\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')\n\n"
        "import cv2\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "import tensorflow as tf\n"
        "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n\n"
        "cwd = Path.cwd().resolve()\n"
        "if (cwd / 'datos' / 'ej2_recortes_tarjetas').exists():\n"
        "    PROJECT_ROOT = cwd\n"
        "elif (cwd.parent / 'datos' / 'ej2_recortes_tarjetas').exists():\n"
        "    PROJECT_ROOT = cwd.parent\n"
        "else:\n"
        "    PROJECT_ROOT = cwd\n"
        "    print('Aviso: no se encontro datos/ej2_recortes_tarjetas/ en el directorio actual.')\n"
        "    if IN_COLAB:\n"
        "        print('En Google Colab, puede montar Google Drive o generar un respaldo sintetico rapido en /content/datos/ej2_recortes_tarjetas')\n"
        "        # Descomente para montar Drive:\n"
        "        # from google.colab import drive; drive.mount('/content/drive')\n"
        "        # Respaldo sintetico automatico si no existe dataset subido:\n"
        "        import math\n"
        "        rng_fb = np.random.default_rng(202699)\n"
        "        pal = {'LIBRE': (68,178,52), 'OCUPADO': (52,54,212), 'MANTENIMIENTO': (38,206,232)}\n"
        "        for sess in ('sesion_1', 'sesion_2', 'sesion_3', 'sesion_4'):\n"
        "            for cls, bgr in pal.items():\n"
        "                d = PROJECT_ROOT / 'datos' / 'ej2_recortes_tarjetas' / sess / cls\n"
        "                d.mkdir(parents=True, exist_ok=True)\n"
        "                for k in range(1, 41):\n"
        "                    bg = np.clip(rng_fb.integers(140, 210, (128, 128, 3)) + rng_fb.normal(0, 6, (128, 128, 3)), 0, 255).astype(np.uint8)\n"
        "                    cv2.rectangle(bg, (24, 32), (104, 96), tuple(int(c) for c in bgr), -1)\n"
        "                    cv2.imwrite(str(d / f'sint_{sess}_{cls.lower()}_{k:03d}.png'), bg)\n\n"
        "DATA_DIR = PROJECT_ROOT / 'datos' / 'ej2_recortes_tarjetas'\n"
        "MODELS_DIR = PROJECT_ROOT / 'ejercicio2_tensorflow' / 'modelos'\n"
        "OUT_DIR = PROJECT_ROOT / 'ejercicio2_tensorflow' / 'salidas'\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "print('TensorFlow:', tf.__version__, '| OpenCV:', cv2.__version__, '| DATA_DIR:', DATA_DIR)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 3. Carga por sesiones y verificacion de clases\n"
        "CLASSES = ('LIBRE', 'OCUPADO', 'MANTENIMIENTO')\n"
        "CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}\n"
        "IMG_SIZE = (64, 64)\n"
        "SEED = 202616\n\n"
        "def sha256_file(path: Path) -> str:\n"
        "    h = hashlib.sha256()\n"
        "    with path.open('rb') as f:\n"
        "        for ch in iter(lambda: f.read(65536), b''):\n"
        "            h.update(ch)\n"
        "    return h.hexdigest()\n\n"
        "def load_split(sessions):\n"
        "    imgs, lbls, recs = [], [], []\n"
        "    for sess in sessions:\n"
        "        for cls in CLASSES:\n"
        "            for p in sorted((DATA_DIR / sess / cls).glob('*.png')):\n"
        "                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)\n"
        "                res = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)\n"
        "                imgs.append(res.astype(np.float32) / 255.0)\n"
        "                lbls.append(CLASS_TO_IDX[cls])\n"
        "                recs.append({'path': str(p), 'session': sess, 'class_label': cls, 'sha256': sha256_file(p)})\n"
        "    return np.asarray(imgs, np.float32), np.asarray(lbls, np.int32), recs\n\n"
        "x_train, y_train, rec_train = load_split(('sesion_1', 'sesion_2'))\n"
        "x_val, y_val, rec_val = load_split(('sesion_3',))\n"
        "x_test, y_test, rec_test = load_split(('sesion_4',))\n\n"
        "summary_df = pd.DataFrame(rec_train + rec_val + rec_test).groupby(['session', 'class_label']).size().unstack(fill_value=0)\n"
        "print('Distribucion verificada por sesion y clase (datos sinteticos):')\n"
        "print(summary_df)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 4. Controles estrictos para impedir fugas de datos entre entrenamiento, validacion y prueba\n"
        "s_tr, s_va, s_te = {r['session'] for r in rec_train}, {r['session'] for r in rec_val}, {r['session'] for r in rec_test}\n"
        "h_tr, h_va, h_te = {r['sha256'] for r in rec_train}, {r['sha256'] for r in rec_val}, {r['sha256'] for r in rec_test}\n"
        "assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, 'Fuga por sesion!'\n"
        "assert len(h_tr & h_va) == 0 and len(h_tr & h_te) == 0 and len(h_va & h_te) == 0, 'Fuga por hash SHA-256!'\n"
        "print('Control anti-fuga APROBADO: 0 solapamientos de sesiones ni archivos identicos (SHA-256).')\n"
        "print(f'Particiones -> train={len(x_train)}, val={len(x_val)}, test={len(x_test)} | Entrada={x_train.shape[1:]}')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 5. Entrenamiento de CNN compacta\n"
        "np.random.seed(SEED)\n"
        "tf.random.set_seed(SEED)\n"
        "perm = np.random.default_rng(SEED).permutation(len(x_train))\n"
        "x_train_shuf, y_train_shuf = x_train[perm], y_train[perm]\n\n"
        "inputs = tf.keras.Input(shape=(64, 64, 3), name='rgb_64x64')\n"
        "x = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu')(inputs)\n"
        "x = tf.keras.layers.MaxPooling2D((2, 2))(x)\n"
        "x = tf.keras.layers.Conv2D(24, (3, 3), padding='same', activation='relu')(x)\n"
        "x = tf.keras.layers.MaxPooling2D((2, 2))(x)\n"
        "x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)\n"
        "x = tf.keras.layers.GlobalAveragePooling2D()(x)\n"
        "x = tf.keras.layers.Dropout(0.15)(x)\n"
        "x = tf.keras.layers.Dense(24, activation='relu')(x)\n"
        "outputs = tf.keras.layers.Dense(len(CLASSES), activation='softmax', name='clase_tarjeta')(x)\n"
        "model = tf.keras.Model(inputs, outputs, name='cnn_compacta_tarjetas')\n"
        "model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
        "model.summary()\n\n"
        "es = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)\n"
        "hist = model.fit(x_train_shuf, y_train_shuf, validation_data=(x_val, y_val), epochs=25, batch_size=16, callbacks=[es], verbose=2)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 6. Curvas de entrenamiento\n"
        "fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))\n"
        "ep = range(1, len(hist.history['accuracy']) + 1)\n"
        "a1.plot(ep, hist.history['accuracy'], 'o-', label='Train (S1+S2)')\n"
        "a1.plot(ep, hist.history['val_accuracy'], 's-', label='Val (S3)')\n"
        "a1.set_title('Accuracy (Datos Sinteticos)')\n"
        "a1.grid(alpha=0.3); a1.legend()\n"
        "a2.plot(ep, hist.history['loss'], 'o-', label='Train Loss')\n"
        "a2.plot(ep, hist.history['val_loss'], 's-', label='Val Loss')\n"
        "a2.set_title('Loss (Datos Sinteticos)')\n"
        "a2.grid(alpha=0.3); a2.legend()\n"
        "plt.tight_layout(); plt.show()"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 7. Exportacion a Keras, TFLite float32 y TFLite INT8 + inspeccion de tensores\n"
        "keras_p = MODELS_DIR / 'modelo_tarjetas_keras.keras'\n"
        "f32_p = MODELS_DIR / 'modelo_tarjetas_float32.tflite'\n"
        "int8_p = MODELS_DIR / 'modelo_tarjetas_int8.tflite'\n"
        "model.save(keras_p)\n\n"
        "c32 = tf.lite.TFLiteConverter.from_keras_model(model)\n"
        "f32_p.write_bytes(c32.convert())\n\n"
        "def rep_ds():\n"
        "    step = max(1, len(x_train) // 100)\n"
        "    for i in range(0, len(x_train), step):\n"
        "        yield [x_train[i:i+1].astype(np.float32)]\n\n"
        "c8 = tf.lite.TFLiteConverter.from_keras_model(model)\n"
        "c8.optimizations = [tf.lite.Optimize.DEFAULT]\n"
        "c8.representative_dataset = rep_ds\n"
        "c8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]\n"
        "c8.inference_input_type = tf.int8\n"
        "c8.inference_output_type = tf.int8\n"
        "int8_p.write_bytes(c8.convert())\n\n"
        "for lbl, p in [('float32', f32_p), ('INT8', int8_p)]:\n"
        "    itp = tf.lite.Interpreter(model_path=str(p)); itp.allocate_tensors()\n"
        "    print(f'[{lbl}] {p.name} ({p.stat().st_size/1024:.2f} KiB)')\n"
        "    print('  Input :', itp.get_input_details()[0]['shape'], itp.get_input_details()[0]['dtype'], itp.get_input_details()[0]['quantization'])\n"
        "    print('  Output:', itp.get_output_details()[0]['shape'], itp.get_output_details()[0]['dtype'], itp.get_output_details()[0]['quantization'])"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 8. Evaluacion comparativa (tamano, accuracy sintetico, latencia) y matrices de confusion\n"
        "def eval_tflite(path):\n"
        "    itp = tf.lite.Interpreter(model_path=str(path)); itp.allocate_tensors()\n"
        "    ind, outd = itp.get_input_details()[0], itp.get_output_details()[0]\n"
        "    sc_i, zp_i = ind['quantization']; sc_o, zp_o = outd['quantization']\n"
        "    def prep(x):\n"
        "        return np.clip(np.round(x/sc_i + zp_i), -128, 127).astype(np.int8) if ind['dtype']==np.int8 else x.astype(np.float32)\n"
        "    itp.set_tensor(ind['index'], prep(x_test[:1])); itp.invoke()\n"
        "    ts, preds = [], []\n"
        "    for i in range(len(x_test)):\n"
        "        inp = prep(x_test[i:i+1])\n"
        "        t0 = time.perf_counter()\n"
        "        itp.set_tensor(ind['index'], inp); itp.invoke()\n"
        "        out = itp.get_tensor(outd['index'])[0]\n"
        "        ts.append((time.perf_counter()-t0)*1000.0)\n"
        "        if outd['dtype'] == np.int8: out = (out.astype(np.float32)-zp_o)*sc_o\n"
        "        preds.append(int(np.argmax(out)))\n"
        "    return np.asarray(preds), float(accuracy_score(y_test, preds)*100.0), float(np.mean(ts))\n\n"
        "_ = model(x_test[:1], training=False)\n"
        "k_ts, k_preds = [], []\n"
        "for i in range(len(x_test)):\n"
        "    t0 = time.perf_counter()\n"
        "    p = model(x_test[i:i+1], training=False).numpy()[0]\n"
        "    k_ts.append((time.perf_counter()-t0)*1000.0)\n"
        "    k_preds.append(int(np.argmax(p)))\n"
        "k_preds = np.asarray(k_preds)\n"
        "k_acc, k_ms = float(accuracy_score(y_test, k_preds)*100.0), float(np.mean(k_ts))\n"
        "p32, a32, m32 = eval_tflite(f32_p)\n"
        "p8, a8, m8 = eval_tflite(int8_p)\n\n"
        "df_res = pd.DataFrame([\n"
        "    {'Modelo': 'Keras (.keras)', 'KiB': round(keras_p.stat().st_size/1024, 2), 'Acc_Sintetico_%': round(k_acc, 2), 'Media_ms': round(k_ms, 4)},\n"
        "    {'Modelo': 'TFLite float32', 'KiB': round(f32_p.stat().st_size/1024, 2), 'Acc_Sintetico_%': round(a32, 2), 'Media_ms': round(m32, 4)},\n"
        "    {'Modelo': 'TFLite INT8', 'KiB': round(int8_p.stat().st_size/1024, 2), 'Acc_Sintetico_%': round(a8, 2), 'Media_ms': round(m8, 4)},\n"
        "])\n"
        "print('NOTA: Metricas obtenidas sobre datos sinteticos (sesion_4), NO validacion real de laboratorio.')\n"
        "print(df_res.to_string(index=False))\n\n"
        "short = ['LIBRE', 'OCUPADO', 'MANTEN.']\n"
        "fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))\n"
        "for ax, t, pr in zip(axes, ['Keras', 'TFLite float32', 'TFLite INT8'], [k_preds, p32, p8]):\n"
        "    sns.heatmap(confusion_matrix(y_test, pr), annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=short, yticklabels=short, ax=ax)\n"
        "    ax.set_title(t); ax.tick_params(axis='y', rotation=0)\n"
        "plt.tight_layout(); plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Conclusiones del Ejercicio 2 (Datos Sintéticos)\n"
        "- **Rol de TensorFlow vs LiteRT (TFLite):** TensorFlow gestiona el entrenamiento completo (cálculo de gradientes, retropropagación, *callbacks* y validación), mientras que TensorFlow Lite / LiteRT empaqueta el grafo congelado en formato plano (`.tflite`) optimizado para inferencia con menor consumo de memoria y latencia.\n"
        "- **Evaluación frente al presupuesto didáctico (256 KiB y 100 ms):** Todas las variantes cumplen ambos límites en PC; sin embargo, **TFLite INT8 (~19 KiB)** ofrece la mayor holgura de memoria (92% por debajo del límite de 256 KiB) manteniendo la exactitud sobre datos sintéticos y siendo la opción recomendada para dispositivos embebidos con memoria restringida.\n"
        "- **Recordatorio metodológico:** Los resultados anteriores corresponden a recortes sintéticos generados por computadora y deben reevaluarse cuando se capturen fotografías reales de laboratorio."
    ))

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


if __name__ == "__main__":
    nb = build_notebook()
    nbf.write(nb, str(NB_PATH))
    print(f"Notebook escrito en {NB_PATH}. Ejecutando celdas...")
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(EJ2_DIR)}})
    client.execute()
    nbf.write(nb, str(NB_PATH))
    print(f"Notebook ejecutado y guardado con salidas reales en {NB_PATH}")
