import cv2
import numpy as np
import os
import glob

# --- CONFIGURACIÓN Y DATOS DEL TABLERO ---
CARPETA_FOTOS = "../fotos_k/"

# Definimos dónde están los marcadores ArUco en el mundo real (mm)
world_points_dict = {
    20: np.array([[550, 550], [650, 550], [650, 650], [550, 650]], dtype=np.float32),
    21: np.array([[2350, 550], [2450, 550], [2450, 650], [2350, 650]], dtype=np.float32),
    22: np.array([[550, 1350], [650, 1350], [650, 1450], [550, 1450]], dtype=np.float32),
    23: np.array([[2350, 1350], [2450, 1350], [2450, 1450], [2350, 1450]], dtype=np.float32)
}
ids_tablero = [20, 21, 22, 23]

# --- FUNCIÓN MATEMÁTICA: DLT ---
# Calcula la relación (Homografía) entre el tablero real y la foto
def compute_homography_dlt(pts_src, pts_dst):
    N = pts_src.shape[0]

    mean_src = np.mean(pts_src, axis=0)
    scale_src = np.sqrt(2) / np.mean(np.linalg.norm(pts_src - mean_src, axis=1))
    T_src = np.array([[scale_src, 0, -scale_src * mean_src[0]],
                      [0, scale_src, -scale_src * mean_src[1]],
                      [0, 0, 1]])

    pts_src_norm = (T_src @ np.column_stack((pts_src, np.ones(N))).T).T[:, :2]

    mean_dst = np.mean(pts_dst, axis=0)
    scale_dst = np.sqrt(2) / np.mean(np.linalg.norm(pts_dst - mean_dst, axis=1))
    T_dst = np.array([[scale_dst, 0, -scale_dst * mean_dst[0]],
                      [0, scale_dst, -scale_dst * mean_dst[1]],
                      [0, 0, 1]])

    pts_dst_norm = (T_dst @ np.column_stack((pts_dst, np.ones(N))).T).T[:, :2]

    A = []
    for i in range(N):
        x, y = pts_src_norm[i]
        u, v = pts_dst_norm[i]
        A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
        A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])

    _, _, Vh = np.linalg.svd(np.array(A))
    H_norm = Vh[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    return H / H[2, 2]

# --- FUNCIÓN MATEMÁTICA: MÉTODO DE ZHANG ---
# Extrae la matriz K (focales y centro) a partir de las homografías
def calibracion_zhang_simplificada_numpy(puntos_objeto, puntos_imagen, ancho, alto):
    print("\n--- Calculando Matriz K (Modelo Lineal Estable) ---")

    cx = ancho / 2.0
    cy = alto / 2.0

    A = []
    b = []

    for obj_pts, img_pts in zip(puntos_objeto, puntos_imagen):
        pts_src_2d = obj_pts[:, :2]
        H = compute_homography_dlt(pts_src_2d, img_pts)

        h1 = H[:, 0]
        h2 = H[:, 1]

        x1, y1, w1 = h1
        x2, y2, w2 = h2

        x1_p = x1 - cx * w1
        y1_p = y1 - cy * w1
        x2_p = x2 - cx * w2
        y2_p = y2 - cy * w2

        A.append([x1_p * x2_p, y1_p * y2_p])
        b.append(-w1 * w2)

        A.append([x1_p**2 - x2_p**2, y1_p**2 - y2_p**2])
        b.append(w2**2 - w1**2)

    A = np.array(A)
    b = np.array(b)

    res, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    X, Y = res[0], res[1]

    if X <= 0 or Y <= 0:
        print("\n[!] Advertencia: Perspectiva insuficiente en las fotos. Forzando fx = fy...")
        A_1d = (A[:, 0] + A[:, 1]).reshape(-1, 1)
        res_1d, _, _, _ = np.linalg.lstsq(A_1d, b, rcond=None)
        X = res_1d[0][0]
        Y = X

    fx = np.sqrt(1.0 / X)
    fy = np.sqrt(1.0 / Y)

    K = np.array([
        [fx,  0.0, cx],
        [0.0, fy,  cy],
        [0.0, 0.0, 1.0]
    ])

    return K

# Preparamos los puntos del mundo en formato 3D (Z=0 para el suelo)
world_points_3d = {}
for aruco_id, pts in world_points_dict.items():
    pts_3d = np.zeros((4, 3), dtype=np.float32)
    pts_3d[:, :2] = pts
    world_points_3d[aruco_id] = pts_3d

# --- PROCESO PRINCIPAL DE CALIBRACIÓN ---
def calibrar():
    print("Procesando fotos...")

    diccionario_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parametros_aruco = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(diccionario_aruco, parametros_aruco)

    puntos_objeto = []
    puntos_imagen = []

    ruta_script = os.path.dirname(os.path.abspath(__file__))
    ruta_busqueda = os.path.join(ruta_script, CARPETA_FOTOS, "*.*")
    archivos = glob.glob(ruta_busqueda)
    archivos_validos = [f for f in archivos if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not archivos_validos:
        print(f"Error: No se encontraron fotos en {CARPETA_FOTOS}")
        return

    shape_imagen = None
    fotos_validas = 0

    # Buscamos y recorremos todas las fotos de la carpeta
    for fname in archivos_validos:
        img = cv2.imread(fname)
        if img is None: continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if shape_imagen is None:
            shape_imagen = (img.shape[0], img.shape[1])

        esquinas, ids, _ = detector.detectMarkers(gray)

        # Si detectamos los 4 marcadores, guardamos los puntos para calibrar
        if ids is not None:
            ids_flat = ids.flatten()
            encontrados = [aruco_id for aruco_id in ids_tablero if aruco_id in ids_flat]

            if len(encontrados) == 4:
                img_obj_pts = []
                img_img_pts = []

                for i, aruco_id in enumerate(ids_flat):
                    if aruco_id in ids_tablero:
                        img_img_pts.extend(esquinas[i][0])
                        img_obj_pts.extend(world_points_3d[aruco_id])

                puntos_objeto.append(np.array(img_obj_pts, dtype=np.float32))
                puntos_imagen.append(np.array(img_img_pts, dtype=np.float32))
                fotos_validas += 1

                cv2.aruco.drawDetectedMarkers(img, esquinas, ids)
                texto_estado = "OK"
                color_texto = (0, 255, 0)
            else:
                texto_estado = f"FALTAN ({len(encontrados)}/4)"
                color_texto = (0, 165, 255)
        else:
            texto_estado = "NINGUNO"
            color_texto = (0, 0, 255)

    if fotos_validas < 3:
        print(f"\nERROR: Se necesitan al menos 3 fotos válidas para calibrar. (Detectadas: {fotos_validas})")
        return

    ancho_img = shape_imagen[1]
    alto_img = shape_imagen[0]

    # Con todos los puntos recogidos, calculamos la matriz K final
    K_matrix_final = calibracion_zhang_simplificada_numpy(puntos_objeto, puntos_imagen, ancho_img, alto_img)

    print("\n¡CALIBRACIÓN FINALIZADA CON ÉXITO!")
    print(f"Fotos procesadas correctamente: {fotos_validas}")
    print("La Matriz Intrínseca (K) calculada con puro Numpy es:\n")
    print(K_matrix_final)

if __name__ == "__main__":
    calibrar()
