import os
import cv2
import numpy as np
from pathlib import Path
# Alejandra Rivera Valenzuela NC = 0200
# --------------------------------------------------
# 1. RUTAS DEL PROYECTO 0200
# --------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales"
CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0200"

RUTA_ORIGINAL = (
    CARPETA_PROYECTO / "yayoi_0200.avif"
    if (CARPETA_PROYECTO / "yayoi_0200.avif").exists()
    else CARPETA_IMAGENES / "yayoi_0200.avif"
)
RUTA_SECUNDARIA = (
    CARPETA_IMAGENES / "imagen-secundaria-0200.avif"
    if (CARPETA_IMAGENES / "imagen-secundaria-0200.avif").exists()
    else CARPETA_PROYECTO / "imagen-secundaria-0200.avif"
)

# Cambia a False si quieres generar todas las imágenes sin pausar ventana por ventana
MOSTRAR_VENTANAS = os.getenv("MOSTRAR_VENTANAS", "true").lower() == "true"

CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)


def leer_imagen(ruta: Path):
    img = cv2.imread(str(ruta))
    if img is not None:
        return img

    try:
        from PIL import Image

        try:
            import pillow_avif  # noqa: F401
        except ImportError:
            pass

        with Image.open(ruta) as pil_img:
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES 0200
# --------------------------------------------------

imagen = leer_imagen(RUTA_ORIGINAL)

if imagen is None:
    raise FileNotFoundError(
        f"No se pudo leer la imagen principal: {RUTA_ORIGINAL}. "
        "Si .avif no abre, conviértela a .jpg o .png."
    )

imagen_b = leer_imagen(RUTA_SECUNDARIA)

if imagen_b is None:
    print(
        f"Aviso: no se encontró o no se pudo leer {RUTA_SECUNDARIA}. "
        "Se usará una copia de la imagen principal como respaldo."
    )
    imagen_b = imagen.copy()

alto, ancho = imagen.shape[:2]

if imagen_b.shape[:2] != (alto, ancho):
    imagen_b = cv2.resize(
        imagen_b,
        (ancho, alto),
        interpolation=cv2.INTER_AREA,
    )

print("Imagen principal (yayoi_0200.avif) leída correctamente.")
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")

# --------------------------------------------------
# 3. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS 0200
# --------------------------------------------------


def guardar_mostrar(nombre, resultado):
    ruta = CARPETA_RESULTADOS / nombre

    guardado = cv2.imwrite(str(ruta), resultado)

    if not guardado:
        raise OSError(f"No se pudo guardar el archivo: {ruta}")

    print("Imagen guardada:", ruta.name)

    if MOSTRAR_VENTANAS:
        cv2.imshow(nombre, resultado)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# 00. Copia de la imagen original
guardar_mostrar("00-imagen-original.jpg", imagen)

# --------------------------------------------------
# 4. TRASLACIÓN 0200
# --------------------------------------------------

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50],
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto),
)

guardar_mostrar("01-traslacion.jpg", imagen_trasladada)

# --------------------------------------------------
# 5. ROTACIÓN: 30, 45 Y 75 GRADOS 0200
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:
    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0,
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto),
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados.jpg",
        imagen_rotada,
    )

# --------------------------------------------------
# 6. VOLTEAR: HORIZONTAL Y VERTICAL 0200
# --------------------------------------------------

imagen_horizontal = cv2.flip(imagen, 1)
guardar_mostrar("03-volteo-horizontal.jpg", imagen_horizontal)

imagen_vertical = cv2.flip(imagen, 0)
guardar_mostrar("04-volteo-vertical.jpg", imagen_vertical)

# --------------------------------------------------
# 7. CIZALLAMIENTO: HORIZONTAL Y VERTICAL 0200
# --------------------------------------------------

factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0],
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto),
)

guardar_mostrar(
    "05-cizallamiento-horizontal.jpg",
    imagen_cizallada_h,
)

factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0],
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto),
)

guardar_mostrar(
    "06-cizallamiento-vertical.jpg",
    imagen_cizallada_v,
)

# --------------------------------------------------
# 8. ESCALADO: ACERCAR Y ALEJAR 0200
# --------------------------------------------------

imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR,
)

guardar_mostrar("07-escalado-acercar.jpg", imagen_acercada)

imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA,
)

guardar_mostrar("08-escalado-alejar.jpg", imagen_alejada)

# --------------------------------------------------
# 9. ARITMÉTICA DE IMÁGENES: PÍXEL A PÍXEL 0200
# --------------------------------------------------

suma = cv2.add(imagen, imagen_b)
guardar_mostrar("09-suma.jpg", suma)

resta = cv2.subtract(imagen, imagen_b)
guardar_mostrar("10-resta.jpg", resta)

multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0,
)
guardar_mostrar("11-multiplicacion.jpg", multiplicacion)

divisor = np.where(imagen_b == 0, 1, imagen_b).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0,
)

guardar_mostrar("12-division.jpg", division)

# --------------------------------------------------
# 10. ENMASCARAMIENTO 0200
# --------------------------------------------------

mascara = np.zeros((alto, ancho), dtype=np.uint8)

centro_mascara = (ancho // 2, alto // 2)
radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1,
)

imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara,
)

guardar_mostrar("13-enmascaramiento.jpg", imagen_enmascarada)

# --------------------------------------------------
# 11. FUSIÓN DE IMÁGENES 0200
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0,
)

guardar_mostrar("14-fusion.jpg", imagen_fusionada)

# --------------------------------------------------
# 12. FINALIZAR 0200
# --------------------------------------------------

print("\n¡Práctica terminada!")
print("Todos los resultados están en:")
print(CARPETA_RESULTADOS)
print("Alejandra Rivera Valenzuela NC = 0200")