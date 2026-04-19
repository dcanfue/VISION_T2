import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ======================================================================
# INSTRUCCIONES: PEGA AQUÍ TU MATRIZ K OBTENIDA DEL MODO VÍDEO (1280x720)
# ======================================================================
K_matrix = np.array([
    [3031.28049,    0.      , 2015.54479],
    [   0.     , 2883.37420, 1438.83992],
    [   0.     ,    0.      ,    1.     ]
])

world_points_dict = {
    20: np.array([[550, 550], [650, 550], [650, 650], [550, 650]], dtype=float),
    21: np.array([[2350, 550], [2450, 550], [2450, 650], [2350, 650]], dtype=float),
    22: np.array([[550, 1350], [650, 1350], [650, 1450], [550, 1450]], dtype=float),
    23: np.array([[2350, 1350], [2450, 1350], [2450, 1450], [2350, 1450]], dtype=float)
}
ids_tablero = [20, 21, 22, 23]

def compute_homography_dlt(pts_src, pts_dst):
    pts_src = np.asarray(pts_src, dtype=float)
    pts_dst = np.asarray(pts_dst, dtype=float)
    N = pts_src.shape[0]

    # Normalización Isotrópica (Matriz de Estabilidad Numérica)
    mean_src = np.mean(pts_src, axis=0)
    dist_src = np.linalg.norm(pts_src - mean_src, axis=1)
    scale_src = np.sqrt(2) / np.mean(dist_src)
    T_src = np.array([[scale_src, 0, -scale_src * mean_src[0]],
                      [0, scale_src, -scale_src * mean_src[1]],
                      [0, 0, 1]])
    
    pts_src_norm = np.ones((N, 3))
    pts_src_norm[:, :2] = pts_src
    pts_src_norm = (T_src @ pts_src_norm.T).T[:, :2]

    mean_dst = np.mean(pts_dst, axis=0)
    dist_dst = np.linalg.norm(pts_dst - mean_dst, axis=1)
    scale_dst = np.sqrt(2) / np.mean(dist_dst)
    T_dst = np.array([[scale_dst, 0, -scale_dst * mean_dst[0]],
                      [0, scale_dst, -scale_dst * mean_dst[1]],
                      [0, 0, 1]])
    
    pts_dst_norm = np.ones((N, 3))
    pts_dst_norm[:, :2] = pts_dst
    pts_dst_norm = (T_dst @ pts_dst_norm.T).T[:, :2]

    # Formación de la Matriz A (DLT)
    A = []
    for i in range(N):
        x, y = pts_src_norm[i]
        u, v = pts_dst_norm[i]
        A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
        A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])
    A = np.array(A)

    # Singular Value Decomposition (SVD) puro por Numpy
    U, S, Vh = np.linalg.svd(A)
    H_norm = Vh[-1].reshape(3, 3)

    # Desnormalizar la H extraída
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    H /= H[-1, -1]
    
    return H

def plot_trajectory_and_markers(trayectoria_t):
    trayectoria_t = np.array(trayectoria_t)
    if len(trayectoria_t) == 0:
        print("No se calcularon traslaciones para graficar.")
        return
    
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Matriz para igualar los puntos virtuales al mismo universo robótico que la cámara (Rotación de 180º en X)
    Mat_Rot_X = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    
    # Dibujar los 4 ArUcos en el campo de batalla (Suelo en Z=0)
    for aruco_id, pts in world_points_dict.items():
        # Extracción y rotación de vértices uno por uno de OpenCV a Robótica
        puntos_rotados = np.array([np.dot(Mat_Rot_X, np.array([pt[0], pt[1], 0])) for pt in pts])
        
        x = np.append(puntos_rotados[:, 0], puntos_rotados[0, 0])
        y = np.append(puntos_rotados[:, 1], puntos_rotados[0, 1])
        z = np.append(puntos_rotados[:, 2], puntos_rotados[0, 2])
        
        ax.plot(x, y, z, color='red', marker='o')
        ax.text(np.mean(x), np.mean(y), 0, f"ID {aruco_id}", color='black', fontsize=10)
    
    # Dibujar la línea azul de la Trayectoria de la Cámara
    X = trayectoria_t[:, 0]
    Y = trayectoria_t[:, 1]
    Z = trayectoria_t[:, 2] 
    
    ax.plot(X, Y, Z, marker='o', linestyle='-', color='blue', label='Trayectoria de la Cámara')
    
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title("Vuelo de Cámara Euclidiano (Cero Funciones Alto Nivel OpenCV)")
    ax.legend()
    
    # Ejes isométricos tridimensionales
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
    mid_x = (X.max()+X.min()) * 0.5
    mid_y = (Y.max()+Y.min()) * 0.5
    mid_z = (Z.max()+Z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()

if __name__ == "__main__":
    ruta_script = os.path.dirname(os.path.abspath(__file__))
    ruta_video = os.path.join(ruta_script, "VideoVision.mp4")
    
    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        print("Error: No se pudo abrir el vídeo.")
        exit()

    diccionario_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parametros_aruco = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(diccionario_aruco, parametros_aruco)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
    frames_por_bloque = int(fps * 2)

    numero_frame = 0
    bloque_actual = 0
    ultimo_bloque_procesado = -1
    
    trayectoria_t = []

    print("--- PIPELINE PURISTA CARGADO (ALGEBRA LINEAL DIRECTA) ---")
    while True:
        bloque_actual = numero_frame // frames_por_bloque
        if bloque_actual == ultimo_bloque_procesado:
            ret = cap.grab()
            if not ret: break
            numero_frame += 1
            continue

        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        esquinas, ids, _ = detector.detectMarkers(gray)

        marcadores_encontrados = {}
        if ids is not None:
            for i, aruco_id in enumerate(ids.flatten()):
                if aruco_id in ids_tablero and aruco_id not in marcadores_encontrados:
                    marcadores_encontrados[aruco_id] = esquinas[i][0]
                    cv2.aruco.drawDetectedMarkers(frame, esquinas, ids)

        if len(marcadores_encontrados) == 4:
            print(f"Frame perfecto {numero_frame}. Extrayendo Homografía DLT y calculando t.")
            ultimo_bloque_procesado = bloque_actual
            
            image_points = []
            world_points = []
            
            for aruco_id in ids_tablero: 
                puntos_imagen = marcadores_encontrados[aruco_id]
                image_points.extend(puntos_imagen)
                world_points.extend(world_points_dict[aruco_id])
                
                centro_x = int(np.mean(puntos_imagen[:, 0]))
                centro_y = int(np.mean(puntos_imagen[:, 1]))
                cv2.circle(frame, (centro_x, centro_y), 10, (0, 255, 0), -1)

            world_pts_arr = np.array(world_points)
            img_pts_arr = np.array(image_points)

            # MATEMÁTICA PURA (REGLA DE ORO)
            
            # 1. Calcular Homografía por DLT con Numpy SVD
            H = compute_homography_dlt(world_pts_arr, img_pts_arr)
            
            # 2. Extraer POSE Completa (Rotación y Traslación t)
            K_inv = np.linalg.inv(K_matrix)
            M = np.dot(K_inv, H)
            lambda_escala = 1.0 / np.linalg.norm(M[:, 0])
            
            r1 = M[:, 0] * lambda_escala
            r2 = M[:, 1] * lambda_escala
            r3 = np.cross(r1, r2)
            t = M[:, 2] * lambda_escala
            
            # Ortogonalizar R mediante SVD para asegurar fisicamente la rotacion real
            R_aprox = np.column_stack((r1, r2, r3))
            U_r, _, Vh_r = np.linalg.svd(R_aprox)
            R = np.dot(U_r, Vh_r)
            
            if np.linalg.det(R) < 0:
                R[:, 2] *= -1
                
            if t[2] < 0:
                t = -t
                R[:, 0] *= -1
                R[:, 1] *= -1
                
            # 3. HALLAR LA POSICIÓN DE LA CÁMARA (C) EN EL MUNDO REAL
            C_cv = -np.dot(R.T, t)
            
            # 4. CAMBIO DE BASE: CONVERTIR DE COORDENADAS "OPENCV" A "ROBÓTICA"
            # OpenCV usa (X Derecha, Y Abajo, Z Profundidad hacia dentro).
            # Para que Z sea la altura física (Arriba) y no "profundidad hacia la mesa",
            # rotamos el mundo matemáticamente 180 grados sobre el eje X. (Det = +1, no es trampa, es pura física).
            Matriz_Rotacion_X_180 = np.array([
                [1,  0,  0],
                [0, -1,  0],
                [0,  0, -1]
            ])
            C_robotica = np.dot(Matriz_Rotacion_X_180, C_cv)
            
            trayectoria_t.append(C_robotica)
            
            cv2.putText(frame, f"POSE EXTRAIDA (Frame {numero_frame})", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
            
            # Mostrar copia redimensionada para que no estalle la ventana
            alto, ancho = frame.shape[:2]
            escala = 1000.0 / max(alto, ancho)
            frame_mostrar = cv2.resize(frame, (int(ancho * escala), int(alto * escala))) if escala < 1.0 else frame
            cv2.imshow('Recoleccion Pure-Math', frame_mostrar)
            
            if cv2.waitKey(1) & 0xFF == ord('q'): 
                break
        else:
            cv2.putText(frame, f"Buscando en bloque {bloque_actual}...", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 165, 255), 4)
            alto, ancho = frame.shape[:2]
            escala = 1000.0 / max(alto, ancho)
            frame_mostrar = cv2.resize(frame, (int(ancho * escala), int(alto * escala))) if escala < 1.0 else frame
            cv2.imshow('Recoleccion Pure-Math', frame_mostrar)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        numero_frame += 1

    cap.release()
    cv2.destroyAllWindows()
    
    print("\nVídeo finalizado. Generando renderización 3D Matplotlib Z=0...")
    plot_trajectory_and_markers(trayectoria_t)