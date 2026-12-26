"""
Módulo de rotaciones y doble recubrimiento SU(2) -> SO(3).
Autores: Leomar Acosta-Ballesteros, Xavier Alejandro Guevara Camanio
Licencia: MIT
"""

import numpy as np
import scipy.linalg as la
from algebras import obtener_generadores_su2


def operador_rotacion_su2(theta, eje, generadores=None):
    """
    Calcula U(theta, n) = exp(-i * theta * (n . J)) en SU(2).
    """
    if generadores is None:
        generadores = obtener_generadores_su2()
    n = np.array(eje, dtype=float)
    norma = np.linalg.norm(n)
    if norma == 0:
        raise ValueError("El vector eje de rotación no puede ser nulo.")
    n = n / norma
    gen = sum(ni * Ji for ni, Ji in zip(n, generadores))
    return la.expm(-1j * theta * gen)


def simular_rotaciones(J=None, eje=(0, 0, 1), mostrar=True):
    """
    Evalúa U(2*pi) = -I y U(4*pi) = +I para ilustrar el doble recubrimiento
    SU(2) -> SO(3).
    """
    if J is None:
        J = obtener_generadores_su2()

    U_2pi = operador_rotacion_su2(2 * np.pi, eje, J)
    U_4pi = operador_rotacion_su2(4 * np.pi, eje, J)

    err_2pi = la.norm(U_2pi - (-np.eye(2)), ord='fro')
    err_4pi = la.norm(U_4pi - np.eye(2), ord='fro')

    if mostrar:
        print("\n" + "=" * 60)
        print("2. EXPONENCIAL DE MATRICES Y DOBLE RECUBRIMIENTO SU(2) -> SO(3)")
        print("=" * 60)
        print(f"Discrepancia U(2*pi) con -I: {err_2pi:.2e}")
        print(f"Discrepancia U(4*pi) con +I: {err_4pi:.2e}")

    return err_2pi, err_4pi


if __name__ == '__main__':
    simular_rotaciones()
