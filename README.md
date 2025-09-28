# 🚨 Detector de Somnolencia con OpenCV + MediaPipe + Pygame

Este proyecto implementa un detector de Somnolencia en tiempo real utilizando la cámara web. Detecta el parpadeo prolongado midiendo el Eye Aspect Ratio (EAR) con MediaPipe FaceMesh y, si los ojos permanecen cerrados durante un número configurable de fotogramas, dispara una alarma sonora con pygame.

## 👁️EAR

El **EAR (Eye Aspect Ratio)** es un indicador que mide la proporción entre la apertura vertical y el ancho horizontal del ojo, utilizando puntos de referencia faciales.  

- Cuando los ojos están **abiertos**, el valor de EAR es relativamente alto.  
- A medida que los ojos se **cierran**, el valor de EAR disminuye.  

La fórmula es:
- `dv1`: distancia vertical 1 (entre puntos p2 y p6)
- `dv2`: distancia vertical 2 (entre puntos p3 y p5)
- `dh`: distancia horizontal (entre puntos p1 y p4)

$$
\mathrm{EAR}=\frac{d_{v1}+d_{v2}}{2\cdot d_{h}}
$$

En otras palabras, el EAR compara la apertura vertical del ojo con su ancho, lo que permite detectar de forma automática parpadeos y estados de somnolencia.

## ✨ Funcionalidades

- Detección en tiempo real de rostro y ojos con MediaPipe FaceMesh.

- Cálculo del EAR (Eye Aspect Ratio) para determinar si los ojos están cerrados.

- Alarma configurable tras cierto número de frames consecutivos con los ojos cerrados.

## 📦 Requisitos

Python 3.9 o superior y las siguientes librerías:

- opencv-python

- mediapipe

- pygame

- numpy


