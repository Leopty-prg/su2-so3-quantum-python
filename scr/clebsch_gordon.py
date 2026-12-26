"""
Módulo de acoplamiento de momento angular 1/2 (x) 1/2 = 1 (+) 0
y cálculo numérico/simbólico de coeficientes de Clebsch-Gordan.
Autores: Leomar Acosta-Ballesteros, Xavier Alejandro Guevara Camanio
Licencia: MIT
"""

import numpy as np
from sympy import Rational
from sympy.physics.quantum.cg import CG
from algebras import obtener_generadores_su2


def calcular_clebsch_gordan(J=None, mostrar=True):
    """
    Diagonaliza simultáneamente J^2 y J_z para el sistema 1/2 (x) 1/2
    y compara los coeficientes numéricos con los valores exactos de SymPy.
    """
    if J is None:
        J = obtener_generadores_su2()

    I2 = np.eye(2, dtype=complex)
    J1 = [np.kron(Ji, I2) for Ji in J]
    J2 = [np.kron(I2, Ji) for Ji in J]
    J_tot = [J1[i] + J2[i] for i in range(3)]

    J_sq = sum(J_tot[i] @ J_tot[i] for i in range(3))
    J_z_tot = J_tot[2]

    # Operador para diagonalización simultánea
    A = J_sq + 0.1 * J_z_tot
    _, eigvecs = np.linalg.eigh(A)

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
    resultados = []

    if mostrar:
        print("\n" + "=" * 60)
        print("3. ACOPLAMIENTO 1/2 (x) 1/2 = 1 (+) 0 Y CLEBSCH-GORDAN")
        print("=" * 60)
        print(f"{'Estado |J,M>':<15} {'Base |m1,m2>':<15} {'Numérico':<12} {'SymPy (CG)':<12} {'Discrepancia':<12}")
        print("-" * 66)

    for J_val, M_val, v in states:
        for idx, (m1, m2) in enumerate(uncoupled):
            num_c = v[idx].real
            cg_sym = float(
                CG(
                    Rational(1, 2), Rational(int(2 * m1), 2),
                    Rational(1, 2), Rational(int(2 * m2), 2),
                    Rational(int(J_val)), Rational(int(M_val)),
                ).doit()
            )
            diff = abs(num_c - cg_sym)
            if abs(num_c) > 1e-4 or abs(cg_sym) > 1e-4:
                resultados.append((int(J_val), int(M_val), m1, m2, num_c, cg_sym, diff))
                if mostrar:
                    print(
                        f"|{int(J_val)},{int(M_val):+d}>         "
                        f"|{m1:+1.1f},{m2:+1.1f}>      "
                        f"{num_c:+9.4f}   {cg_sym:+9.4f}   {diff:9.2e}"
                    )

    return resultados


if __name__ == '__main__':
    calcular_clebsch_gordan()
