"""
Módulo de álgebras de Lie su(2) y so(3) para la enseñanza del espín 1/2.
Autores: Leomar Acosta-Ballesteros, Xavier Alejandro Guevara Camanio
Licencia: MIT
"""

import numpy as np
import scipy.linalg as la


def obtener_generadores_su2():
    """Retorna los generadores J_i = sigma_i / 2 de su(2)."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return [sx / 2.0, sy / 2.0, sz / 2.0]


def obtener_generadores_so3():
    """Retorna los generadores L_i de so(3) en la representación vectorial 3x3."""
    Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex)
    Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]], dtype=complex)
    Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex)
    return [Lx, Ly, Lz]


def conmutador(A, B):
    """Calcula el conmutador [A, B] = AB - BA."""
    return A @ B - B @ A


def verificar_conmutadores(mostrar=True):
    """
    Verifica numéricamente las relaciones de conmutación de su(2) y so(3)
    usando la norma de Frobenius.
    """
    J = obtener_generadores_su2()
    L = obtener_generadores_so3()

    err_su2 = [
        la.norm(conmutador(J[0], J[1]) - 1j * J[2], ord='fro'),
        la.norm(conmutador(J[1], J[2]) - 1j * J[0], ord='fro'),
        la.norm(conmutador(J[2], J[0]) - 1j * J[1], ord='fro'),
    ]

    err_so3 = [
        la.norm(conmutador(L[0], L[1]) - 1j * L[2], ord='fro'),
        la.norm(conmutador(L[1], L[2]) - 1j * L[0], ord='fro'),
        la.norm(conmutador(L[2], L[0]) - 1j * L[1], ord='fro'),
    ]

    if mostrar:
        print("=" * 60)
        print("1. VERIFICACIÓN DE RELACIONES DE CONMUTACIÓN")
        print("=" * 60)
        print(f"||[J_x, J_y] - i J_z||_F = {err_su2[0]:.2e}")
        print(f"||[J_y, J_z] - i J_x||_F = {err_su2[1]:.2e}")
        print(f"||[J_z, J_x] - i J_y||_F = {err_su2[2]:.2e}")
        print(f"||[L_x, L_y] - i L_z||_F = {err_so3[0]:.2e}")
        print(f"||[L_y, L_z] - i L_x||_F = {err_so3[1]:.2e}")
        print(f"||[L_z, L_x] - i L_y||_F = {err_so3[2]:.2e}")

    return J, err_su2, err_so3


if __name__ == '__main__':
    verificar_conmutadores()
