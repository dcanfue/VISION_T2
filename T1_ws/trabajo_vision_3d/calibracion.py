import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import least_squares

# K_matrix será calculada del video
K_matrix = None

world_points_dict = {
    20: np.array([[550, 550], [650, 550], [650, 650], [550, 650]], dtype=float),
    21: np.array([[2350, 550], [2450, 550], [2450, 650], [2350, 650]], dtype=float),
    22: np.array([[550, 1350], [650, 1350], [650, 1450], [550, 1450]], dtype=float),
    23: np.array([[2350, 1350], [2450, 1350], [2450, 1450], [2350, 1450]], dtype=float)
}
ids_tablero = [20, 21, 22, 23]

def calcular_K_del_video(ruta_video):
    print("\n" + "="*60)
    print("CALIBRANDO MATRIZ K A PARTIR DEL VIDEO (TODOS LOS FRAMES)")
    print("="*60)
    
    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        print("Error: No se pudo abrir el video")
        return None
    
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Resolución video: {ancho}x{alto}")
    print(f"Total frames: {total_frames}")
    
    diccionario_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parametros_aruco = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(diccionario_aruco, parametros_aruco)
    
    homografias = []
    frames_calib = []   # número de frame de cada homografía
    errores_calib = []  # error de reproyección de cada homografía
    all_world_pts = []  # Puntos 3D para Fase 5
    all_img_pts = []    # Puntos 2D para Fase 5
    frame_actual = 0
    PASO_FRAMES = 30  # procesar 1 de cada 30 frames
    
    print(f"Recorriendo el vídeo para acumular homografías (1 de cada {PASO_FRAMES} frames)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_actual % PASO_FRAMES != 0:
            frame_actual += 1
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        esquinas, ids, _ = detector.detectMarkers(gray)
        
        marcadores_encontrados = {}
        if ids is not None:
            for i, aruco_id in enumerate(ids.flatten()):
                if aruco_id in ids_tablero:
                    marcadores_encontrados[aruco_id] = esquinas[i][0]
        
        if len(marcadores_encontrados) == 4:
            image_points = []
            world_points = []
            
            for aruco_id in ids_tablero:
                image_points.extend(marcadores_encontrados[aruco_id])
                world_points.extend(world_points_dict[aruco_id])
            
            world_pts_arr = np.array(world_points, dtype=float)
            img_pts_arr = np.array(image_points, dtype=float)
            
            H = compute_homography_dlt(world_pts_arr, img_pts_arr)
            
            # Error de esta homografía: distancia media mundo→imagen
            world_h = np.column_stack([world_pts_arr, np.ones(len(world_pts_arr))])
            proj_h = (H @ world_h.T).T
            proj_h = proj_h[:, :2] / proj_h[:, 2:3]
            error_h = float(np.mean(np.linalg.norm(img_pts_arr - proj_h, axis=1)))
            
            homografias.append(H)
            frames_calib.append(frame_actual)
            errores_calib.append(error_h)
            all_world_pts.append(world_pts_arr)
            all_img_pts.append(img_pts_arr)
            print(f"  Frame {frame_actual}: Homografía #{len(homografias)} calculada  (error H: {error_h:.2f}px)")
        
        frame_actual += 1
    
    cap.release()
    
    if len(homografias) < 4:
        print(f"ERROR: Se necesitan al menos 4 homografías. Solo se encontraron {len(homografias)}.")
        return None
    
    print(f"\nTotal homografías acumuladas: {len(homografias)}")
    print("Calculando K (incluyendo cx, cy algebraicos) mediante método Zhang completo...")
    
    # -----------------------------------------------------------------------
    # Método Zhang completo: resolver la matriz B = K^{-T} K^{-1} (simétrica)
    # Las restricciones de ortogonalidad de cada homografía dan ecuaciones
    # lineales sobre los 6 elementos independientes de B:
    #   B = [B11 B12 B13]
    #       [B12 B22 B23]
    #       [B13 B23 B33]
    # Para una cámara sin sesgo: B12 = 0, por lo que tenemos 5 incógnitas:
    #   b = [B11, B22, B13, B23, B33]
    # -----------------------------------------------------------------------
    def vij(H, i, j):
        """Vector de restricción v_ij para la homografía H (columnas 0-indexadas)."""
        hi = H[:, i]
        hj = H[:, j]
        return np.array([
            hi[0]*hj[0],
            hi[0]*hj[1] + hi[1]*hj[0],
            hi[1]*hj[1],
            hi[2]*hj[0] + hi[0]*hj[2],
            hi[2]*hj[1] + hi[1]*hj[2],
            hi[2]*hj[2]
        ])

    V = []
    for H in homografias:
        v12 = vij(H, 0, 1)
        v11 = vij(H, 0, 0)
        v22 = vij(H, 1, 1)
        V.append(v12)
        V.append(v11 - v22)
    V = np.array(V)

    # Resolver V @ b = 0 → vector singular de V
    _, _, Vh = np.linalg.svd(V)
    b = Vh[-1]   # b = [B11, B12, B22, B13, B23, B33]
    B11, B12, B22, B13, B23, B33 = b

    # Forzar B12=0 (sin sesgo): recalcular con 5 incógnitas [B11, B22, B13, B23, B33]
    # Extraemos columnas correspondientes (índices 0,2,3,4,5) y resolvemos de nuevo
    V5 = V[:, [0, 2, 3, 4, 5]]
    _, _, Vh5 = np.linalg.svd(V5)
    b5 = Vh5[-1]   # [B11, B22, B13, B23, B33]
    B11, B22, B13, B23, B33 = b5
    B12 = 0.0

    # Recuperar parámetros intrínsecos de B
    # (fórmulas de Zhang 1999, Appendix B)
    denom = B11 * B22 - B12 ** 2

    cy = (B12 * B13 - B11 * B23) / denom
    lam = B33 - (B13 ** 2 + cy * (B12 * B13 - B11 * B23)) / B11

    if B11 <= 0 or B22 <= 0 or lam / B11 <= 0 or lam / B22 <= 0:
        print("[!] Advertencia: solución B inestable. Usando cx=ancho/2, cy=alto/2 como respaldo.")
        cx = ancho / 2.0
        cy = alto / 2.0
        fx_sq = lam / B11 if (B11 > 0 and lam / B11 > 0) else (ancho * 1.2) ** 2
        fy_sq = lam * B11 / denom if (denom != 0 and lam * B11 / denom > 0) else fx_sq
    else:
        fx_sq = lam / B11
        fy_sq = lam * B22 / denom
        cx = B13 / (-lam / fx_sq)
        # cx directamente desde la fórmula de Zhang
        cx = -B13 * fx_sq / lam
        # cy ya calculado
    
    fx = np.sqrt(abs(fx_sq))
    fy = np.sqrt(abs(fy_sq))

    # Validación de rango razonable
    if not (100 < fx < 100000):
        print(f"[!] fx={fx:.1f} fuera de rango. Verificar puntos mundo e imagen.")
    if not (100 < fy < 100000):
        print(f"[!] fy={fy:.1f} fuera de rango. Verificar puntos mundo e imagen.")
    if not (0 < cx < ancho):
        print(f"[!] cx={cx:.1f} fuera del ancho ({ancho}). Usando ancho/2 como respaldo.")
        cx = ancho / 2.0
    if not (0 < cy < alto):
        print(f"[!] cy={cy:.1f} fuera del alto ({alto}). Usando alto/2 como respaldo.")
        cy = alto / 2.0

    print(f"  fx = {fx:.2f} px")
    print(f"  fy = {fy:.2f} px")
    print(f"  cx = {cx:.2f} px  (calculado, imagen ancho={ancho})")
    print(f"  cy = {cy:.2f} px  (calculado, imagen alto={alto})")

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy,  cy],
        [0.0, 0.0, 1.0]
    ])

    print("\n" + "="*60)
    print("--- FASE 5: OPTIMIZACIÓN NO LINEAL (Levenberg-Marquardt) ---")
    
    n_views = len(homografias)
    # Intrínsicos iniciales: [fx, fy, cx, cy, k1, k2]
    # k1 y k2 se inicializan en 0 (sin distorsión)
    intrinsics_init = np.array([fx, fy, cx, cy, 0.0, 0.0])
    
    extrinsics_init = []
    K_inv = np.linalg.inv(K)
    for H in homografias:
        h1 = H[:, 0]
        h2 = H[:, 1]
        h3 = H[:, 2]
        
        lam = 1.0 / np.linalg.norm(K_inv @ h1)
        r1 = lam * (K_inv @ h1)
        r2 = lam * (K_inv @ h2)
        r3 = np.cross(r1, r2)
        t = lam * (K_inv @ h3)
        
        R_approx = np.column_stack((r1, r2, r3))
        U_rot, _, Vh_rot = np.linalg.svd(R_approx)
        R_valid = U_rot @ Vh_rot
        if np.linalg.det(R_valid) < 0:
            R_valid = -R_valid
            
        rvec, _ = cv2.Rodrigues(R_valid)
        extrinsics_init.extend(rvec.flatten())
        extrinsics_init.extend(t.flatten())
        
    x0 = np.concatenate((intrinsics_init, extrinsics_init))
    
    def reprojection_residuals(params, n_views, all_world_pts, all_img_pts):
        f_x, f_y, c_x, c_y, k1, k2 = params[:6]
        extrinsics = params[6:].reshape((n_views, 6))
        
        res = []
        for i in range(n_views):
            rvec = extrinsics[i, :3]
            tvec = extrinsics[i, 3:]
            R, _ = cv2.Rodrigues(rvec)
            
            pts_2d = all_world_pts[i]
            pts_3d = np.column_stack((pts_2d, np.zeros(len(pts_2d))))
            
            # Transformar al sistema de la cámara
            pts_cam = (R @ pts_3d.T).T + tvec
            
            # Proyectar en el plano imagen normalizado
            x = pts_cam[:, 0] / pts_cam[:, 2]
            y = pts_cam[:, 1] / pts_cam[:, 2]
            
            # Aplicar modelo de distorsión radial de Zhang
            r2 = x**2 + y**2
            dist_factor = 1.0 + k1 * r2 + k2 * (r2**2)
            x_dist = x * dist_factor
            y_dist = y * dist_factor
            
            # Proyectar a píxeles
            u = f_x * x_dist + c_x
            v = f_y * y_dist + c_y
            
            proj_pts = np.column_stack((u, v))
            error = (proj_pts - all_img_pts[i]).flatten()
            res.extend(error)
            
        return np.array(res)

    print(f"Optimizando {len(x0)} parámetros ({n_views} vistas)... (puede tardar un momento)")
    opt_res = least_squares(
        reprojection_residuals, x0, method='lm', 
        args=(n_views, all_world_pts, all_img_pts), max_nfev=500
    )
    
    x_opt = opt_res.x
    fx_opt, fy_opt, cx_opt, cy_opt, k1_opt, k2_opt = x_opt[:6]
    
    K_opt = np.array([
        [fx_opt, 0.0, cx_opt],
        [0.0, fy_opt, cy_opt],
        [0.0, 0.0, 1.0]
    ])
    
    print("\n[Fase 5 Completada]")
    print(f"Mejora del error total de reproyección: {opt_res.cost:.2f} (final)")
    print(f"Coeficientes de distorsión calculados: k1={k1_opt:.5f}, k2={k2_opt:.5f}")
    
    datos_calibracion = {
        "frames": frames_calib,
        "errores_H": errores_calib,
        "k1": k1_opt,
        "k2": k2_opt
    }
    
    return K_opt, datos_calibracion

def compute_homography_dlt(pts_src, pts_dst):
    pts_src = np.asarray(pts_src, dtype=float)
    pts_dst = np.asarray(pts_dst, dtype=float)
    N = pts_src.shape[0]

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

    A = []
    for i in range(N):
        x, y = pts_src_norm[i]
        u, v = pts_dst_norm[i]
        A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
        A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])
    A = np.array(A)

    U, S, Vh = np.linalg.svd(A)
    H_norm = Vh[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    H /= H[-1, -1]

    return H

def ransac_homografia(pts_src, pts_dst, iteraciones=1000, umbral_error=2.0):
    N = len(pts_src)
    mejor_inliers = 0
    H_best = None
    inliers_mask_best = None
    
    np.random.seed(42)
    
    for iter_num in range(iteraciones):
        indices_aleatorios = np.random.choice(N, size=4, replace=False)
        pts_src_sample = pts_src[indices_aleatorios]
        pts_dst_sample = pts_dst[indices_aleatorios]
        
        try:
            H_candidata = compute_homography_dlt(pts_src_sample, pts_dst_sample)
        except:
            continue
        
        pts_src_homog = np.ones((N, 3))
        pts_src_homog[:, :2] = pts_src
        pts_dst_proyectados_homog = (H_candidata @ pts_src_homog.T).T
        pts_dst_proyectados = pts_dst_proyectados_homog[:, :2] / pts_dst_proyectados_homog[:, 2:3]
        
        errores = np.linalg.norm(pts_dst - pts_dst_proyectados, axis=1)
        inliers_mask = errores < umbral_error
        num_inliers = np.sum(inliers_mask)
        
        if num_inliers > mejor_inliers:
            mejor_inliers = num_inliers
            H_best = H_candidata
            inliers_mask_best = inliers_mask
    
    if mejor_inliers >= 4:
        pts_src_inliers = pts_src[inliers_mask_best]
        pts_dst_inliers = pts_dst[inliers_mask_best]
        H_best = compute_homography_dlt(pts_src_inliers, pts_dst_inliers)
    
    return H_best, inliers_mask_best, mejor_inliers

def calcular_error_reproyeccion(world_points, image_points, K, R, t):
    world_pts_2d = np.array(world_points, dtype=float)
    image_pts = np.array(image_points, dtype=float)
    
    world_pts_3d = np.column_stack([world_pts_2d, np.zeros(len(world_pts_2d))])
    pts_cam = (R @ world_pts_3d.T + t[:, np.newaxis]).T
    pts_img_homogeneos = (K @ pts_cam.T).T
    pts_img_proyectados = pts_img_homogeneos[:, :2] / pts_img_homogeneos[:, 2:3]
    
    errores = np.linalg.norm(image_pts - pts_img_proyectados, axis=1)
    error_medio = np.mean(errores)
    error_max = np.max(errores)
    
    return errores, error_medio, error_max, pts_img_proyectados

def matriz_rotacion_a_euler(R):
    sin_pitch = -R[2, 0]
    sin_pitch = np.clip(sin_pitch, -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    
    cos_pitch = np.cos(pitch)
    
    if abs(cos_pitch) > 1e-6:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        yaw = 0
        roll = np.arctan2(-R[0, 1], R[1, 1])
    
    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)

def plot_trajectory_and_markers(trayectoria_t, rotaciones=None):
    trayectoria_t = np.array(trayectoria_t)
    if len(trayectoria_t) == 0:
        print("No se calcularon traslaciones para graficar.")
        return

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Matriz para invertir los ejes Y y Z del mundo (para que se vea natural)
    Mat_Rot_X = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])

    # 1. Dibujar los marcadores ArUco
    for aruco_id, pts in world_points_dict.items():
        puntos_rotados = np.array([np.dot(Mat_Rot_X, np.array([pt[0], pt[1], 0])) for pt in pts])
        x = np.append(puntos_rotados[:, 0], puntos_rotados[0, 0])
        y = np.append(puntos_rotados[:, 1], puntos_rotados[0, 1])
        z = np.append(puntos_rotados[:, 2], puntos_rotados[0, 2])

        ax.plot(x, y, z, color='gray', marker='o', linewidth=2)
        ax.text(np.mean(x), np.mean(y), 0, f"ID {aruco_id}", color='black', fontsize=10, fontweight='bold')

    # 2. Dibujar la línea de la trayectoria
    X = trayectoria_t[:, 0]
    Y = trayectoria_t[:, 1]
    Z = trayectoria_t[:, 2]
    
    if rotaciones is None:
        ax.plot(X, Y, Z, marker='o', linestyle='-', color='blue', label='Trayectoria', linewidth=1.5, markersize=3, alpha=0.7)
    else:
        ax.plot(X, Y, Z, linestyle='-', color='gray', label='Trayectoria', linewidth=1, alpha=0.5)
    
    # 3. Dibujar la orientación de la cámara (Sistema de ejes RGB)
    if rotaciones is not None and len(rotaciones) == len(trayectoria_t):
        longitud_eje = 80.0
        paso_muestreo = max(1, len(rotaciones) // 20) # Mostrar 20 cámaras a lo largo del camino
        
        for i in range(0, len(rotaciones), paso_muestreo):
            pos = trayectoria_t[i]
            R = rotaciones[i]
            
            # Extraer los ejes de la cámara en el mundo (Columnas de la traspuesta)
            # Y aplicar la misma corrección de perspectiva visual que a los puntos
            ejes_camara = np.dot(Mat_Rot_X, R.T)
            
            eje_x = ejes_camara[:, 0] # Rojo
            eje_y = ejes_camara[:, 1] # Verde
            eje_z = ejes_camara[:, 2] # Azul (Visión)
            
            # Dibujar Eje X (Derecha de la cámara)
            ax.quiver(pos[0], pos[1], pos[2], 
                     eje_x[0] * longitud_eje, eje_x[1] * longitud_eje, eje_x[2] * longitud_eje,
                     color='red', arrow_length_ratio=0.1, linewidth=2)
            
            # Dibujar Eje Y (Abajo de la cámara)
            ax.quiver(pos[0], pos[1], pos[2], 
                     eje_y[0] * longitud_eje, eje_y[1] * longitud_eje, eje_y[2] * longitud_eje,
                     color='green', arrow_length_ratio=0.1, linewidth=2)
            
            # Dibujar Eje Z (Hacia adelante / Lente)
            ax.quiver(pos[0], pos[1], pos[2], 
                     eje_z[0] * longitud_eje, eje_z[1] * longitud_eje, eje_z[2] * longitud_eje,
                     color='blue', arrow_length_ratio=0.2, linewidth=3)
            
            # Un puntito negro para marcar el centro óptico de la cámara
            ax.scatter(pos[0], pos[1], pos[2], color='black', s=20)
    
    # 4. Estética de la gráfica
    if rotaciones is not None and len(rotaciones) == len(trayectoria_t):
        # Trucos para la leyenda (crear líneas invisibles para que la leyenda explique los colores)
        import matplotlib.lines as mlines
        leyenda_x = mlines.Line2D([], [], color='red', label='Cámara: Eje X (Derecha)')
        leyenda_y = mlines.Line2D([], [], color='green', label='Cámara: Eje Y (Abajo)')
        leyenda_z = mlines.Line2D([], [], color='blue', label='Cámara: Eje Z (Frente/Lente)')
        ax.legend(handles=[leyenda_x, leyenda_y, leyenda_z], loc='upper left')
        ax.set_title("Orientación y Trayectoria 3D (Ejes Locales de la Cámara)", fontsize=14, fontweight='bold')
    else:
        ax.legend(loc='upper left')
        ax.set_title("Trayectoria 3D de la Cámara (Sin Ejes)", fontsize=14, fontweight='bold')

    ax.set_xlabel("X (mm)", fontsize=12)
    ax.set_ylabel("Y (mm)", fontsize=12)
    ax.set_zlabel("Z (mm)", fontsize=12)

    # Ajustar proporciones de la caja para que los ejes midan lo mismo visualmente
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
    mid_x = (X.max()+X.min()) * 0.5
    mid_y = (Y.max()+Y.min()) * 0.5
    mid_z = (Z.max()+Z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()
    plt.show()

def plot_reprojection_regression_unified(image_points, projected_points, inliers_mask):
    """
    Grafica los residuos de reproyección (Error Real - Proyectado) en una sola gráfica,
    combinando X e Y, y diferenciando los puntos descartados (Outliers).
    """
    image_points = np.array(image_points)
    projected_points = np.array(projected_points)
    inliers_mask = np.array(inliers_mask, dtype=bool)
    
    if len(image_points) == 0:
        print("No hay datos para graficar.")
        return

    # Juntamos las coordenadas X e Y en un solo arreglo de 1 dimensión
    vals_real = np.concatenate([image_points[:, 0], image_points[:, 1]])
    vals_proj = np.concatenate([projected_points[:, 0], projected_points[:, 1]])
    
    # Como juntamos X e Y, debemos duplicar la máscara de RANSAC para que coincida el tamaño
    mask_combinada = np.concatenate([inliers_mask, inliers_mask])

    # El error o residuo exacto en píxeles (qué tan lejos cayó el real del proyectado)
    errores = vals_real - vals_proj

    plt.figure(figsize=(12, 8))

    # Graficamos PRIMERO los OUTLIERS (los ignorados por RANSAC)
    plt.scatter(vals_proj[~mask_combinada], errores[~mask_combinada], 
                alpha=0.8, color='red', marker='x', s=60, 
                label='Outliers (Ignorados por RANSAC)')
    
    # Graficamos SEGUNDO los INLIERS (los buenos)
    plt.scatter(vals_proj[mask_combinada], errores[mask_combinada], 
                alpha=0.4, color='blue', edgecolor='black', s=40, 
                label='Inliers (Usados en el modelo)')

    # Línea ideal: si todo fuera perfecto, el error sería 0 en todos los puntos
    plt.axhline(0, color='green', linestyle='--', linewidth=3, label='Perfección (Error = 0 px)')

    plt.title('Dispersión de Error de Reproyección (Todos los puntos y ejes combinados)', fontsize=15, fontweight='bold')
    plt.xlabel('Coordenada Proyectada por el Modelo (px)', fontsize=13)
    plt.ylabel('Error Residual (Real - Proyectado) (px)', fontsize=13)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.4)
    
    plt.tight_layout()
    plt.show()

def plot_calibracion_por_frame(frames, errores_H):
    """
    Gráfica de calidad de calibración: error de homografía por frame.
    Muestra qué frames aportaron homografías buenas (inliers) y cuáles
    eran demasiado ruidosas (outliers) basándose en la mediana + IQR.
    """
    frames = np.array(frames)
    errores = np.array(errores_H)

    if len(errores) == 0:
        print("No hay datos de calibración para graficar.")
        return

    # Umbral robusto: mediana + 1.5*IQR
    q1, q3 = np.percentile(errores, [25, 75])
    iqr = q3 - q1
    umbral = np.median(errores) + 1.5 * iqr

    inliers_mask = errores <= umbral
    outliers_mask = ~inliers_mask

    fig, ax = plt.subplots(figsize=(14, 6))

    # Outliers
    ax.scatter(frames[outliers_mask], errores[outliers_mask],
               color='red', marker='x', s=80, linewidths=2,
               label=f'Outliers descartados ({np.sum(outliers_mask)})', zorder=3)

    # Inliers
    ax.scatter(frames[inliers_mask], errores[inliers_mask],
               color='steelblue', alpha=0.8, s=50, edgecolors='black', linewidths=0.5,
               label=f'Inliers usados en K ({np.sum(inliers_mask)})', zorder=3)

    # Línea de error medio de inliers
    media_inliers = float(np.mean(errores[inliers_mask]))
    ax.axhline(media_inliers, color='green', linestyle='--', linewidth=2,
               label=f'Error medio inliers: {media_inliers:.2f} px')

    # Línea de umbral
    ax.axhline(umbral, color='orange', linestyle=':', linewidth=2,
               label=f'Umbral outlier: {umbral:.2f} px')

    ax.set_title('Calidad de Homografías por Frame (Calibración Zhang)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Número de Frame', fontsize=12)
    ax.set_ylabel('Error de Reproyección de Homografía (px)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    ruta_script = os.path.dirname(os.path.abspath(__file__))
    ruta_video = os.path.join(ruta_script, "VideoVision.mp4")

    resultado = calcular_K_del_video(ruta_video)
    if resultado is None:
        print("Error: No se pudo calcular K del video")
        exit()
    K_matrix, datos_calibracion = resultado

    print("\n" + "="*60)
    print("MATRIZ INTRÍNSECA K CALCULADA:")
    print("="*60)
    print(K_matrix)
    print(f"  fx = {K_matrix[0,0]:.4f} px")
    print(f"  fy = {K_matrix[1,1]:.4f} px")
    print(f"  cx = {K_matrix[0,2]:.4f} px")
    print(f"  cy = {K_matrix[1,2]:.4f} px")
    print("="*60 + "\n")

    if K_matrix is None:
        print("Error: No se pudo calcular K del video")
        exit()

    # Gráfica 0: Calidad de homografías de calibración por frame
    plot_calibracion_por_frame(datos_calibracion["frames"], datos_calibracion["errores_H"])

    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        print("Error: No se pudo abrir el vídeo.")
        exit()

    diccionario_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parametros_aruco = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(diccionario_aruco, parametros_aruco)

    umbral_movimiento_mm = 10.0
    frames_minimo_espaciado = 2
    
    numero_frame = 0
    ultimo_frame_procesado = -frames_minimo_espaciado
    ultima_posicion_guardada = None

    trayectoria_t = []
    rotaciones = []
    errores_reproyeccion = []
    
    # LISTAS PARA ALMACENAR DATOS DE LA GRÁFICA
    todos_puntos_reales = []
    todos_puntos_proyectados = []
    todos_es_inlier = [] # <- AQUÍ GUARDAMOS QUÉ PUNTOS SON OUTLIERS

    print("--- PIPELINE PURISTA CARGADO (ALGEBRA LINEAL DIRECTA) ---")
    while True:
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

        if len(marcadores_encontrados) == 4 and (numero_frame - ultimo_frame_procesado) >= frames_minimo_espaciado:
            ultimo_frame_procesado = numero_frame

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

            # EXTRAEMOS LA MÁSCARA INLIERS DE RANSAC
            H, inliers_mask, num_inliers = ransac_homografia(
                world_pts_arr, img_pts_arr, 
                iteraciones=1000, 
                umbral_error=3.0
            )
            
            K_inv = np.linalg.inv(K_matrix)
            M = np.dot(K_inv, H)
            lambda_escala = 1.0 / np.linalg.norm(M[:, 0])

            r1 = M[:, 0] * lambda_escala
            r2 = M[:, 1] * lambda_escala
            r3 = np.cross(r1, r2)
            t = M[:, 2] * lambda_escala

            R_aprox = np.column_stack((r1, r2, r3))
            U_r, _, Vh_r = np.linalg.svd(R_aprox)
            R = np.dot(U_r, Vh_r)

            if np.linalg.det(R) < 0:
                R[:, 2] *= -1

            if t[2] < 0:
                t = -t
                R[:, 0] *= -1
                R[:, 1] *= -1

            C_cv = -np.dot(R.T, t)

            Matriz_Rotacion_X_180 = np.array([
                [1,  0,  0],
                [0, -1,  0],
                [0,  0, -1]
            ])
            C_robotica = np.dot(Matriz_Rotacion_X_180, C_cv)

            debe_guardar = False
            if ultima_posicion_guardada is None:
                debe_guardar = True
                distancia_mov = 0
            else:
                distancia_mov = np.linalg.norm(C_robotica - ultima_posicion_guardada)
                if distancia_mov >= umbral_movimiento_mm:
                    debe_guardar = True
            
            if debe_guardar:
                errores, error_medio, error_max, pts_proyectados = calcular_error_reproyeccion(
                    world_pts_arr, img_pts_arr, K_matrix, R, t
                )
                
                trayectoria_t.append(C_robotica)
                rotaciones.append(R)
                errores_reproyeccion.extend(errores)
                ultima_posicion_guardada = C_robotica.copy()
                
                # GUARDAR PUNTOS Y LA MÁSCARA PARA LA GRÁFICA UNIFICADA
                todos_puntos_reales.extend(img_pts_arr)
                todos_puntos_proyectados.extend(pts_proyectados)
                # Si inliers_mask es None (fallo de ransac), asumimos todo True para no romper el array
                if inliers_mask is not None:
                    todos_es_inlier.extend(inliers_mask)
                else:
                    todos_es_inlier.extend([True]*len(img_pts_arr))
                
                yaw, pitch, roll = matriz_rotacion_a_euler(R)
                print(f"✓ Frame {numero_frame} GUARDADO (movimiento: {distancia_mov:.2f}mm)")
                cv2.putText(frame, f"POSE GUARDADA (Frame {numero_frame})", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
            else:
                cv2.putText(frame, f"Detectado pero no guardado (Frame {numero_frame})", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 165, 255), 3)

            alto, ancho = frame.shape[:2]
            escala = 1000.0 / max(alto, ancho)
            frame_mostrar = cv2.resize(frame, (int(ancho * escala), int(alto * escala))) if escala < 1.0 else frame
            cv2.imshow('Recoleccion Pure-Math', frame_mostrar)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            alto, ancho = frame.shape[:2]
            escala = 1000.0 / max(alto, ancho)
            frame_mostrar = cv2.resize(frame, (int(ancho * escala), int(alto * escala))) if escala < 1.0 else frame
            cv2.imshow('Recoleccion Pure-Math', frame_mostrar)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        numero_frame += 1

    cap.release()
    cv2.destroyAllWindows()

    print("\nVídeo finalizado. Generando gráficas...")
    
    # 1. Trayectoria sin ejes (solo línea)
    plot_trajectory_and_markers(trayectoria_t, None)
    
    # 1b. Trayectoria con ejes (orientación 3D)
    plot_trajectory_and_markers(trayectoria_t, rotaciones)
    
    # 2. Histograma
    if len(errores_reproyeccion) > 0:
        plt.figure(figsize=(10, 6))
        plt.hist(errores_reproyeccion, bins=50, color='blue', alpha=0.7, edgecolor='black')
        plt.xlabel('Error de Reproyección (píxeles)')
        plt.ylabel('Frecuencia')
        plt.title('Histograma de Errores de Reproyección')
        plt.grid(True, alpha=0.3)
        plt.axvline(np.mean(errores_reproyeccion), color='red', linestyle='--', linewidth=2, label=f'Media: {np.mean(errores_reproyeccion):.3f}px')
        plt.axvline(np.median(errores_reproyeccion), color='green', linestyle='--', linewidth=2, label=f'Mediana: {np.median(errores_reproyeccion):.3f}px')
        plt.legend()
        plt.tight_layout()
        plt.show()