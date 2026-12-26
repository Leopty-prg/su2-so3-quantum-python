"""
Simulación numérica de su(2) y SO(3) en Python para la enseñanza del espín 1/2
Autores: Leomar Acosta-Ballesteros, Xavier Alejandro Guevara Camanio
Licencia: MIT
"""

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from sympy.physics.quantum.cg import CG
from sympy import Rational

def verificar_conmutadores():
    print("=" * 60)
    print("1. VERIFICACIÓN DE RELACIONES DE CONMUTACIÓN")
    print("=" * 60)

    # Generadores de su(2) (J_i = sigma_i / 2)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    J = [sx / 2.0, sy / 2.0, sz / 2.0]

    comm = lambda A, B: A @ B - B @ A

    err_su2 = [
        la.norm(comm(J[0], J[1]) - 1j * J[2], ord='fro'),
        la.norm(comm(J[1], J[2]) - 1j * J[0], ord='fro'),
        la.norm(comm(J[2], J[0]) - 1j * J[1], ord='fro')
    ]

    print(f"||[J_x, J_y] - i J_z||_F = {err_su2[0]:.2e}")
    print(f"||[J_y, J_z] - i J_x||_F = {err_su2[1]:.2e}")
    print(f"||[J_z, J_x] - i J_y||_F = {err_su2[2]:.2e}")

    # Generadores de so(3) en representación vectorial 3x3
    Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex)
    Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]], dtype=complex)
    Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex)
    L = [Lx, Ly, Lz]

    err_so3 = [
        la.norm(comm(L[0], L[1]) - 1j * L[2], ord='fro'),
        la.norm(comm(L[1], L[2]) - 1j * L[0], ord='fro'),
        la.norm(comm(L[2], L[0]) - 1j * L[1], ord='fro')
    ]

    print(f"||[L_x, L_y] - i L_z||_F = {err_so3[0]:.2e}")
    print(f"||[L_y, L_z] - i L_x||_F = {err_so3[1]:.2e}")
    print(f"||[L_z, L_x] - i L_y||_F = {err_so3[2]:.2e}")

    return J, err_su2, err_so3

def simular_rotaciones(J):
    print("\n" + "=" * 60)
    print("2. EXPONENCIAL DE MATRICES Y DOBLE RECUBRIMIENTO SU(2) -> SO(3)")
    print("=" * 60)

    def U_rot(theta, n):
        n = np.array(n, dtype=float) / np.linalg.norm(n)
        gen = sum(ni * Ji for ni, Ji in zip(n, J))
        return la.expm(-1j * theta * gen)

    U_2pi = U_rot(2 * np.pi, [0, 0, 1])
    U_4pi = U_rot(4 * np.pi, [0, 0, 1])

    err_2pi = la.norm(U_2pi - (-np.eye(2)), ord='fro')
    err_4pi = la.norm(U_4pi - np.eye(2), ord='fro')

    print(f"Discrepancia U(2*pi) con -I: {err_2pi:.2e}")
    print(f"Discrepancia U(4*pi) con +I: {err_4pi:.2e}")

    return err_2pi, err_4pi

def calcular_clebsch_gordan(J):
    print("\n" + "=" * 60)
    print("3. ACOPLAMIENTO 1/2 (x) 1/2 = 1 (+) 0 Y CLEBSCH-GORDAN")
    print("=" * 60)

    I2 = np.eye(2, dtype=complex)
    J1 = [np.kron(Ji, I2) for Ji in J]
    J2 = [np.kron(I2, Ji) for Ji in J]
    J_tot = [J1[i] + J2[i] for i in range(3)]

    J_sq = sum(J_tot[i] @ J_tot[i] for i in range(3))
    J_z_tot = J_tot[2]

    # Operador para diagonalización simultánea
    A = J_sq + 0.1 * J_z_tot
    eigvals, eigvecs = np.linalg.eigh(A)

    uncoupled = [(0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)]
    states = []

    for i in range(4):
        v = eigvecs[:, i]
        # Ajuste de fase de Condon-Shortley
        for k in range(4):
            if abs(v[k]) > 1e-5:
                v = v / (v[k] / abs(v[k]))
                break

        val_Jsq = np.real(np.vdot(v, J_sq @ v))
        val_Jz = np.real(np.vdot(v, J_z_tot @ v))
        J_val = round((-1.0 + np.sqrt(1.0 + 4.0 * max(0.0, val_Jsq))) / 2.0, 1)
        M_val = round(val_Jz, 1)
        states.append((J_val, M_val, v))

    states = sorted(states, key=lambda s: (-s[0], -s[1]))

    print(f"{'Estado |J,M>':<15} {'Base |m1,m2>':<15} {'Numérico':<12} {'SymPy (CG)':<12} {'Discrepancia':<12}")
    print("-" * 66)

    for J_val, M_val, v in states:
        for idx, (m1, m2) in enumerate(uncoupled):
            num_c = v[idx].real
            cg_sym = float(CG(Rational(1, 2), Rational(int(2*m1), 2),
                              Rational(1, 2), Rational(int(2*m2), 2),
                              Rational(int(J_val)), Rational(int(M_val))).doit())
            diff = abs(num_c - cg_sym)
            if abs(num_c) > 1e-4 or abs(cg_sym) > 1e-4:
                print(f"|{int(J_val)},{int(M_val):+d}>         |{m1:+1.1f},{m2:+1.1f}>      {num_c:+9.4f}   {cg_sym:+9.4f}   {diff:9.2e}")

if __name__ == '__main__':
    J, _, _ = verificar_conmutadores()
    simular_rotaciones(J)
    calcular_clebsch_gordan(J)
