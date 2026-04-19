import cv2
import numpy as np
import os
import glob

CARPETA_FOTOS = "../fotos_k/"

world_points_dict = {
    20: np.array([[550, 550], [650, 550], [650, 650], [550, 650]], dtype=np.float32),
    21: np.array([[2350, 550], [2450, 550], [2450, 650], [2350, 650]], dtype=np.float32),
    22: np.array([[550, 1350], [650, 1350], [650, 1450], [550, 1450]], dtype=np.float32),
    23: np.array([[2350, 1350], [2450, 1350], [2450, 1450], [2350, 1450]], dtype=np.float32)
}
ids_tablero = [20, 21, 22, 23]

world_points_3d = {}
for aruco_id, pts in world_points_dict.items():
    pts_3d = np.zeros((4, 3), dtype=np.float32)
    pts_3d[:, :2] = pts
    world_points_3d[aruco_id] = pts_3d

def calibrar():
    print("Procesando...")
    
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
        print(f"Error: {CARPETA_FOTOS}")
        return

    shape_imagen = None

    for fname in archivos_validos:
        img = cv2.imread(fname)
        if img is None:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if shape_imagen is None:
            shape_imagen = gray.shape[::-1]

        esquinas, ids, _ = detector.detectMarkers(gray)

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
                
                cv2.aruco.drawDetectedMarkers(img, esquinas, ids)
                texto_estado = "OK"
                color_texto = (0, 255, 0)
            else:
                texto_estado = f"FALTAN ({len(encontrados)}/4)"
                color_texto = (0, 165, 255)
        else:
            texto_estado = "NINGUNO"
            color_texto = (0, 0, 255)

        alto, ancho = img.shape[:2]
        max_dim = 800.0
        escala = max_dim / max(alto, ancho)
        if escala < 1.0:
            img_mostrar = cv2.resize(img, (int(ancho * escala), int(alto * escala)))
        else:
            img_mostrar = img
            
        cv2.putText(img_mostrar, f"{texto_estado} - {os.path.basename(fname)}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color_texto, 2)
        cv2.imshow('Calibracion (Detectado)', img_mostrar)
        cv2.waitKey(500)

    cv2.destroyAllWindows()

    if len(puntos_objeto) == 0:
        return

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(puntos_objeto, puntos_imagen, shape_imagen, None, None)

    print(mtx)
    print(dist)
    print(ret)

if __name__ == "__main__":
    calibrar()
