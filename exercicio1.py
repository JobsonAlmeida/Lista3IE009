# Solve the adaptive identification exercise with the provided .mat files.
# We'll compute the Wiener solution (M=2), run LMS, Sign-Error LMS, and RLS,
# and generate the requested plots for both Gaussian and impulsive-noise datasets.

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# -------------------- Helper functions --------------------
def build_regressors(x, M=2):
    """Return U (T-M+1 x M) and aligned target dvec (same length)."""
    x = np.asarray(x).ravel()
    T = len(x)
    N = T - (M - 1)
    U = np.zeros((N, M))
    for i in range(M):
        U[:, i] = x[(M - 1 - i):(M - 1 - i + N)]
    return U

def sample_moments(U, d):
    """Estimate Rx, p, and rd=E[d^2]."""
    N = U.shape[0]
    Rx = (U.T @ U) / N
    p = (U.T @ d) / N
    rd = float((d.T @ d) / N)
    return Rx, p, rd

def wiener_solution(Rx, p):
    return np.linalg.solve(Rx, p)

def lms(U, d, mu, w0=None):
    """Standard LMS; returns weights and error^2 per step."""
    N, M = U.shape
    if w0 is None:
        w = np.zeros(M)
    else:
        w = np.array(w0, dtype=float)
    W = np.zeros((N, M))
    e2 = np.zeros(N)
    for n in range(N):
        u = U[n]
        y = float(u @ w)
        e = d[n] - y
        w = w + mu * u * e
        W[n] = w
        e2[n] = e**2
    return W, e2

def sign_error_lms(U, d, mu, w0=None):
    N, M = U.shape
    if w0 is None:
        w = np.zeros(M)
    else:
        w = np.array(w0, dtype=float)
    W = np.zeros((N, M))
    e2 = np.zeros(N)
    for n in range(N):
        u = U[n]
        y = float(u @ w)
        e = d[n] - y
        w = w + mu * u * np.sign(e)
        W[n] = w
        e2[n] = e**2
    return W, e2

def rls(U, d, lam=0.99, delta=100.0, w0=None):
    """RLS with forgetting factor lam and initial P0 = delta*I."""
    N, M = U.shape
    if w0 is None:
        w = np.zeros(M)
    else:
        w = np.array(w0, dtype=float)
    P = delta * np.eye(M)
    W = np.zeros((N, M))
    e2 = np.zeros(N)
    for n in range(N):
        u = U[n][:, None]  # column
        y = float((w @ u).squeeze())
        e = d[n] - y
        g_den = lam + (u.T @ P @ u).item()
        k = (P @ u) / g_den
        w = w + (k.flatten() * e)
        P = (P - k @ u.T @ P) / lam
        W[n] = w
        e2[n] = e**2
    return W, e2

def make_contour_and_paths(Rx, p, rd, paths, labels, title):
    # Build grid around solutions for contour
    w_opt = wiener_solution(Rx, p)
    w0s = [w[:,0] for w in paths]
    w1s = [w[:,1] for w in paths]
    all_w0 = np.concatenate(w0s + [np.array([w_opt[0]])])
    all_w1 = np.concatenate(w1s + [np.array([w_opt[1]])])
    w0_min, w0_max = np.min(all_w0), np.max(all_w0)
    w1_min, w1_max = np.min(all_w1), np.max(all_w1)
    pad0 = 0.15 * max(1e-6, abs(w0_max - w0_min))
    pad1 = 0.15 * max(1e-6, abs(w1_max - w1_min))
    w0_lin = np.linspace(w0_min - pad0, w0_max + pad0, 150)
    w1_lin = np.linspace(w1_min - pad1, w1_max + pad1, 150)
    W0, W1 = np.meshgrid(w0_lin, w1_lin)
    J = np.zeros_like(W0)
    for i in range(W0.shape[0]):
        for j in range(W0.shape[1]):
            wv = np.array([W0[i, j], W1[i, j]])
            J[i, j] = rd - 2 * (wv @ p) + (wv @ Rx @ wv)
    plt.figure(figsize=(7, 6))
    CS = plt.contour(W0, W1, J, levels=15)
    plt.clabel(CS, inline=1, fontsize=8)
    for W, lbl in zip(paths, labels):
        plt.plot(W[:,0], W[:,1], marker='.', linewidth=1, label=lbl)
    plt.scatter([w_opt[0]], [w_opt[1]], marker='x', s=80, label='Wiener (ótimo)')
    plt.xlabel('w0')
    plt.ylabel('w1')
    plt.title(title)
    plt.legend()
    plt.grid(True)

def plot_learning_curve(e2_list, labels, title):
    plt.figure(figsize=(7, 4))
    for e2, lbl in zip(e2_list, labels):
        plt.plot(e2, label=lbl)
    plt.xlabel('Iteração n')
    plt.ylabel('Erro instantâneo ao quadrado')
    plt.title(title)
    plt.grid(True)
    plt.legend()

def plot_coeff_evolution(W_list, labels, title):
    plt.figure(figsize=(7, 4))
    for W, lbl in zip(W_list, labels):
        plt.plot(W[:,0], label=f'{lbl}: w0')
        plt.plot(W[:,1], label=f'{lbl}: w1')
    plt.xlabel('Iteração n')
    plt.ylabel('Valor do coeficiente')
    plt.title(title)
    plt.grid(True)
    plt.legend()

# -------------------- Load datasets --------------------
gdata = loadmat('./dados_identificacao_ruido_gaussiano.mat')
idata = loadmat('./dados_identificacao_ruido_impulsivo.mat')

# The .mat files may store x and d under different variable names; try common ones.
def get_xd(mat):
    for k in ['x','xn','x_vec','xv','x_n']:
        if k in mat:
            xv = mat[k].squeeze()
            break
    else:
        # fallback: first numeric vector
        xv = None
        for k,v in mat.items():
            if isinstance(v, np.ndarray) and v.ndim==2 and (v.shape[0]==1 or v.shape[1]==1):
                xv = v.squeeze()
                break
    for k in ['d','dn','d_vec','dv','d_n','y']:
        if k in mat:
            dv = mat[k].squeeze()
            break
    else:
        dv = None
        for k,v in mat.items():
            if isinstance(v, np.ndarray) and v.ndim==2 and (v.shape[0]==1 or v.shape[1]==1) and v.size==xv.size:
                if v is not xv:
                    dv = v.squeeze()
                    break
    return xv, dv

xg, dg = get_xd(gdata)
xi, di = get_xd(idata)

# Build regressors and align d
M = 2
Ug = build_regressors(xg, M=M)
Ui = build_regressors(xi, M=M)
# align d vectors: skip first M-1 samples
dg_al = dg[M-1:]
di_al = di[M-1:]

# -------------------- (a) Wiener solution (Gaussian) --------------------
Rx_g, p_g, rd_g = sample_moments(Ug, dg_al)
wopt_g = wiener_solution(Rx_g, p_g)

# -------------------- Algorithms hyperparameters --------------------
# Normalize step-size for LMS using trace(Rx) heuristic.
mu_lms = 0.2 / np.trace(Rx_g)  # passo de aprendizado do algoritmo LMS Maior → mais rápido, menos estável

mu_sign = 0.1 / np.linalg.norm(np.diag(Rx_g))  # passo de aprendizado do algoritmo sinal de erro Menor → mais robusto a outliers

lam_rls = 0.995 # fator de esquecimento do algoritmo RLS Próximo de 1 → mais suave

delta_rls = 100.0 # Condição inicial da matriz P para algoritmo RLS. Maior → aprendizado inicial rápido

# -------------------- Run algorithms (Gaussian) --------------------
W_lms_g, e2_lms_g = lms(Ug, dg_al, mu=mu_lms, w0=np.zeros(M))
W_sgn_g, e2_sgn_g = sign_error_lms(Ug, dg_al, mu=mu_sign, w0=np.zeros(M))
W_rls_g, e2_rls_g = rls(Ug, dg_al, lam=lam_rls, delta=delta_rls, w0=np.zeros(M))

# -------------------- Plots for (b), (c), (d) - Gaussian --------------------

make_contour_and_paths(Rx_g, p_g, rd_g,
                       paths=[W_lms_g, W_sgn_g, W_rls_g],
                       labels=['LMS', 'Sinal do erro', 'RLS'],
                       title='Trajetórias sobre curvas de nível J(w) – ruído gaussiano')


plot_learning_curve([e2_lms_g,],
                    labels=['LMS'],
                    title='Evolução do erro instantâneo – ruído gaussiano')


plot_learning_curve([e2_sgn_g],
                    labels=['Sinal do erro'],
                    title='Evolução do erro instantâneo – ruído gaussiano')


plot_learning_curve([e2_rls_g],
                    labels=['RLS'],
                    title='Evolução do erro instantâneo – ruído gaussiano')

plot_learning_curve([e2_lms_g, e2_sgn_g, e2_rls_g],
                    labels=['LMS', 'Sinal do erro', 'RLS'],
                    title='Evolução do erro instantâneo – ruído gaussiano')


#----

plot_coeff_evolution([W_lms_g, W_sgn_g, W_rls_g],
                     labels=['LMS', 'Sinal do erro', 'RLS'],
                     title='Evolução dos coeficientes – ruído gaussiano')

# -------------------- (e) Repeat (a) and (d) for impulsive-noise dataset --------------------

Rx_i, p_i, rd_i = sample_moments(Ui, di_al)
wopt_i = wiener_solution(Rx_i, p_i)

# Use the same hyperparameters (could be tuned separately)
W_lms_i, e2_lms_i = lms(Ui, di_al, mu=mu_lms, w0=np.zeros(M))
W_sgn_i, e2_sgn_i = sign_error_lms(Ui, di_al, mu=mu_sign, w0=np.zeros(M))
W_rls_i, e2_rls_i = rls(Ui, di_al, lam=lam_rls, delta=delta_rls, w0=np.zeros(M))

make_contour_and_paths(Rx_i, p_i, rd_i,
                       paths=[W_lms_i, W_sgn_i, W_rls_i],
                       labels=['LMS', 'Sinal do erro', 'RLS'],
                       title='Trajetórias sobre curvas de nível J(w) – ruído impulsivo')

plot_learning_curve([e2_lms_i, e2_sgn_i, e2_rls_i],
                    labels=['LMS', 'Sinal do erro', 'RLS'],
                    title='Evolução do erro instantâneo – ruído impulsivo')

# Coefficient evolution (impulsive)
plot_coeff_evolution([W_lms_i, W_sgn_i, W_rls_i],
                     labels=['LMS', 'Sinal do erro', 'RLS'],
                     title='Evolução dos coeficientes – ruído impulsivo')

# Print the Wiener solutions for both cases
print("Wiener (M=2) – ruído gaussiano:", wopt_g)
print("Wiener (M=2) – ruído impulsivo:", wopt_i)

# # Show figures
plt.show()
