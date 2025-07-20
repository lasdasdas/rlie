import sympy
from sympy import symbols, cos, sin, pprint, series

t = symbols("t")
p1, p2 = symbols("p1 p2")


def proc_func(expr, var, x0=0, n=2):
    s = expr.series(var, x0=x0, n=n)
    pprint(s.removeO())


r_jac_se2 = [
    sin(t) / t,
    (1.0 - cos(t)) / t,
    (t * p1 - p2 + p2 * cos(t) - p1 * sin(t)) / (t * t),
    (cos(t) - 1.0) / t,
    sin(t) / t,
    (t * p2 + p1 - p1 * cos(t) - p2 * sin(t)) / (t * t),
    sympy.Number(0.0),
    sympy.Number(0.0),
    sympy.Number(1.0),
]

l_jac_se2 = [
    sin(t) / t,
    (cos(t) - 1.0) / t,
    (t * p1 + p2 - p2 * cos(t) - p1 * sin(t)) / (t * t),
    (1.0 - cos(t)) / t,
    sin(t) / t,
    (-p1 + t * p2 + p1 * cos(t) - p2 * sin(t)) / (t * t),
    sympy.Number(0.0),
    sympy.Number(0.0),
    sympy.Number(1.0),
]

print("--- Right Jacobian SE2 ---")
for expr_item in r_jac_se2:
    proc_func(expr_item, t)

print("\n--- Left Jacobian SE2 ---")
for expr_item in l_jac_se2:
    proc_func(expr_item, t)
