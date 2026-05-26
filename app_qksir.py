import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons, make_circles, load_iris
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, r2_score

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityStatevectorKernel


# ============================================================
# Page setup
# ============================================================

st.set_page_config(
    page_title="Quantum Kernel SIR App",
    layout="wide"
)

st.title("Quantum Kernel SIR App")
st.markdown(
    """
    This app implements an empirical **Kernel Sliced Inverse Regression**
    procedure and compares:

    1. Linear SIR  
    2. RBF Kernel SIR  
    3. Quantum Kernel SIR using Qiskit's `ZZFeatureMap`

    The purpose is not to claim quantum advantage, but to test whether a
    quantum kernel can be inserted into a genuine Kernel SIR pipeline.
    """
)


# ============================================================
# Sidebar
# ============================================================

st.sidebar.header("Settings")

dataset_name = st.sidebar.selectbox(
    "Dataset",
    [
        "Synthetic nonlinear regression",
        "Moons classification",
        "Circles classification",
        "Iris 3-class classification"
    ]
)

n_samples = st.sidebar.slider("Number of samples", 20, 80, 40, step=10)
noise = st.sidebar.slider("Noise", 0.01, 0.40, 0.10, step=0.01)

n_slices = st.sidebar.slider("Number of slices for regression", 3, 8, 5, step=1)

rbf_gamma = st.sidebar.slider("RBF gamma", 0.1, 5.0, 1.0, step=0.1)
q_reps = st.sidebar.slider("ZZFeatureMap reps", 1, 3, 1, step=1)

test_size = st.sidebar.slider("Test size", 0.2, 0.5, 0.3, step=0.05)

run_button = st.button("Run Kernel SIR Experiment")


# ============================================================
# Dataset generation
# ============================================================

def load_dataset(name, n_samples, noise):
    """
    Returns X, y, task_type.
    task_type is either 'regression' or 'classification'.
    """
    rng = np.random.default_rng(42)

    if name == "Synthetic nonlinear regression":
        n = n_samples
        p = 4
        X = rng.normal(size=(n, p))

        # Nonlinear response depending on a few hidden directions.
        y = (
            np.sin(2.0 * X[:, 0])
            + 0.8 * X[:, 1] ** 2
            - 0.5 * X[:, 2]
            + noise * rng.normal(size=n)
        )
        return X, y, "regression"

    elif name == "Moons classification":
        X, y = make_moons(
            n_samples=n_samples,
            noise=noise,
            random_state=42
        )
        return X, y, "classification"

    elif name == "Circles classification":
        X, y = make_circles(
            n_samples=n_samples,
            noise=noise,
            factor=0.5,
            random_state=42
        )
        return X, y, "classification"

    else:
        iris = load_iris()
        X = iris.data[:, :4]
        y = iris.target

        if n_samples < len(y):
            idx = rng.choice(len(y), size=n_samples, replace=False)
            X = X[idx]
            y = y[idx]

        return X, y, "classification"


# ============================================================
# Slicing
# ============================================================

def make_slices(y, task_type, n_slices):
    """
    For classification, slices are class labels.
    For regression, slices are quantile bins of y.
    """
    y = np.asarray(y)

    if task_type == "classification":
        return y.astype(int)

    # Regression slicing by empirical quantiles.
    quantiles = np.linspace(0, 1, n_slices + 1)
    cut_points = np.quantile(y, quantiles)

    # Remove duplicate cut points if y has ties.
    cut_points = np.unique(cut_points)

    # If too few unique cuts, fall back to rank-based slicing.
    if len(cut_points) <= 2:
        ranks = np.argsort(np.argsort(y))
        slices = np.floor(n_slices * ranks / len(y)).astype(int)
        slices = np.minimum(slices, n_slices - 1)
        return slices

    # np.digitize returns bins 1,...,len(cut_points)
    slices = np.digitize(y, cut_points[1:-1], right=True)
    return slices.astype(int)


# ============================================================
# Centering kernel matrix
# ============================================================

def center_kernel(K):
    """
    Double-center a kernel matrix:
        K_c = H K H,
    where H = I - 1/n 11^T.
    """
    K = np.asarray(K)
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


# ============================================================
# Linear SIR
# ============================================================

def linear_sir_embedding(X, slices, n_components=2):
    """
    Classical empirical SIR.

    X should already be standardized.
    slices encode the response slices.

    M_SIR = sum_h p_h mean_h mean_h^T.
    """
    X = np.asarray(X)
    slices = np.asarray(slices)

    n, p = X.shape
    labels = np.unique(slices)

    M = np.zeros((p, p))

    for h in labels:
        idx = slices == h
        p_h = np.mean(idx)

        if np.sum(idx) == 0:
            continue

        mean_h = X[idx].mean(axis=0).reshape(-1, 1)
        M += p_h * (mean_h @ mean_h.T)

    eigvals, eigvecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]

    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    d = min(n_components, p)
    B = eigvecs[:, :d]
    Z = X @ B

    # Pad to 2D if necessary.
    if Z.shape[1] == 1:
        Z = np.column_stack([Z[:, 0], np.zeros(Z.shape[0])])

    return Z[:, :2], eigvals


# ============================================================
# Kernel SIR
# ============================================================

def kernel_sir_embedding(K, slices, n_components=2, ridge=1e-8):
    """
    Empirical Kernel SIR using slice means in RKHS.

    Let Phi_i be centered feature vectors in an RKHS.
    For each slice h,

        mu_h = (1/n_h) sum_{i in h} Phi_i.

    Kernel SIR studies the RKHS operator

        M = sum_h p_h mu_h tensor mu_h.

    Since all mu_h lie in span{Phi_i}, we compute the leading
    directions using the Gram matrix among weighted slice means.

    Construction:
        B_{i,h} = sqrt(p_h)/n_h if i belongs to slice h, else 0.
        weighted slice mean h = sum_i B_{i,h} Phi_i.

    The H x H Gram matrix among these weighted slice means is

        G = B^T K_c B.

    If beta is an eigenvector of G, then the corresponding RKHS direction is
        v = sum_h beta_h weighted_mu_h.

    The coordinate of sample i along v is
        z_i = <Phi_i, v> = (K_c B beta)_i.
    """
    K = np.asarray(K)
    slices = np.asarray(slices)

    n = K.shape[0]
    Kc = center_kernel(K)

    labels = np.unique(slices)
    Hs = len(labels)

    B = np.zeros((n, Hs))

    for j, h in enumerate(labels):
        idx = slices == h
        n_h = np.sum(idx)

        if n_h == 0:
            continue

        p_h = n_h / n
        B[idx, j] = np.sqrt(p_h) / n_h

    G = B.T @ Kc @ B

    # Small ridge for numerical stability.
    G = G + ridge * np.eye(G.shape[0])

    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]

    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    d = min(n_components, Hs)
    Beta = eigvecs[:, :d]

    Z = Kc @ B @ Beta

    # Standardize coordinates for visualization and downstream comparison.
    Z = StandardScaler().fit_transform(Z)

    if Z.shape[1] == 1:
        Z = np.column_stack([Z[:, 0], np.zeros(Z.shape[0])])

    return Z[:, :2], eigvals


# ============================================================
# Evaluation
# ============================================================

def evaluate_embedding(Z, y, task_type, test_size):
    """
    For classification: logistic regression accuracy.
    For regression: linear regression R^2.
    """
    Z_train, Z_test, y_train, y_test = train_test_split(
        Z,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if task_type == "classification" else None
    )

    if task_type == "classification":
        clf = LogisticRegression(max_iter=1000)
        clf.fit(Z_train, y_train)
        pred = clf.predict(Z_test)
        return accuracy_score(y_test, pred)

    else:
        reg = LinearRegression()
        reg.fit(Z_train, y_train)
        pred = reg.predict(Z_test)
        return r2_score(y_test, pred)


# ============================================================
# Plot helpers
# ============================================================

def scatter_plot(Z, color, title, task_type):
    fig, ax = plt.subplots()

    sc = ax.scatter(Z[:, 0], Z[:, 1], c=color)

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")

    if task_type == "regression":
        fig.colorbar(sc, ax=ax, label="y")

    return fig


def heatmap_plot(K, title):
    fig, ax = plt.subplots()
    im = ax.imshow(K)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    return fig


# ============================================================
# Initial screen
# ============================================================

if not run_button:
    st.info("Choose settings in the sidebar and click 'Run Kernel SIR Experiment'.")
    st.stop()


# ============================================================
# Main execution
# ============================================================

X, y, task_type = load_dataset(dataset_name, n_samples, noise)

X_std = StandardScaler().fit_transform(X)

# Quantum kernels are often sensitive to input scale.
# Map each feature into [0, pi].
X_q = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(X_std)

slices = make_slices(y, task_type, n_slices)

st.subheader("Dataset Summary")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.write(f"Dataset: {dataset_name}")

with col_b:
    st.write(f"Task type: {task_type}")

with col_c:
    st.write(f"Number of slices: {len(np.unique(slices))}")


# ============================================================
# Kernel computations
# ============================================================

st.subheader("Kernel Computation")

with st.spinner("Computing RBF kernel..."):
    K_rbf = rbf_kernel(X_std, X_std, gamma=rbf_gamma)

feature_dim = X_q.shape[1]
feature_map = ZZFeatureMap(feature_dimension=feature_dim, reps=q_reps)
qkernel = FidelityStatevectorKernel(feature_map=feature_map)

with st.spinner("Computing quantum kernel matrix. This may take a while..."):
    K_q = qkernel.evaluate(x_vec=X_q)


# ============================================================
# SIR embeddings
# ============================================================

st.subheader("Kernel SIR Embeddings")

with st.spinner("Computing Linear SIR, RBF Kernel SIR, and Quantum Kernel SIR..."):
    Z_linear, eig_linear = linear_sir_embedding(X_std, slices, n_components=2)
    Z_rbf, eig_rbf = kernel_sir_embedding(K_rbf, slices, n_components=2)
    Z_q, eig_q = kernel_sir_embedding(K_q, slices, n_components=2)


score_linear = evaluate_embedding(Z_linear, y, task_type, test_size)
score_rbf = evaluate_embedding(Z_rbf, y, task_type, test_size)
score_q = evaluate_embedding(Z_q, y, task_type, test_size)


# ============================================================
# Display data and kernels
# ============================================================

st.subheader("Original Data and Kernel Matrices")

c1, c2, c3 = st.columns(3)

with c1:
    # If original dimension is bigger than 2, display first two standardized coordinates.
    st.pyplot(scatter_plot(X_std[:, :2], y, "Original data: first two standardized features", task_type))

with c2:
    st.pyplot(heatmap_plot(K_rbf, "RBF Kernel Matrix"))

with c3:
    st.pyplot(heatmap_plot(K_q, "Quantum Kernel Matrix"))


# ============================================================
# Display embeddings
# ============================================================

metric_name = "Accuracy" if task_type == "classification" else "R^2"

st.subheader("Embedding Comparison")

d1, d2, d3 = st.columns(3)

with d1:
    st.pyplot(
        scatter_plot(
            Z_linear,
            y,
            f"Linear SIR, {metric_name}={score_linear:.3f}",
            task_type
        )
    )

with d2:
    st.pyplot(
        scatter_plot(
            Z_rbf,
            y,
            f"RBF Kernel SIR, {metric_name}={score_rbf:.3f}",
            task_type
        )
    )

with d3:
    st.pyplot(
        scatter_plot(
            Z_q,
            y,
            f"Quantum Kernel SIR, {metric_name}={score_q:.3f}",
            task_type
        )
    )


# ============================================================
# Score table
# ============================================================

st.subheader("Downstream Evaluation")

st.table(
    {
        "Method": [
            "Linear SIR",
            "RBF Kernel SIR",
            "Quantum Kernel SIR"
        ],
        metric_name: [
            score_linear,
            score_rbf,
            score_q
        ],
        "Leading eigenvalues": [
            np.round(eig_linear[:3], 4),
            np.round(eig_rbf[:3], 4),
            np.round(eig_q[:3], 4)
        ]
    }
)


# ============================================================
# Circuit
# ============================================================

st.subheader("Quantum Feature Map Circuit")

st.text(feature_map.draw(output="text"))


# ============================================================
# Explanation
# ============================================================

st.subheader("Mathematical Interpretation")

st.markdown(
    f"""
    ### 1. Classical SIR

    Classical SIR searches for directions that preserve information about the response.
    After slicing the response into groups, it constructs

    $$
    \\widehat M_{{\\mathrm{{SIR}}}}
    =
    \\sum_h \\hat p_h \\bar x_h \\bar x_h^T.
    $$

    The leading eigenvectors of this matrix give the SIR projection.

    ### 2. Kernel SIR

    Kernel SIR maps each observation into a reproducing kernel Hilbert space:

    $$
    x_i \\mapsto \\Phi(x_i) \\in \\mathcal H.
    $$

    For each slice, we compute the empirical slice mean in the RKHS:

    $$
    \\hat\\mu_h
    =
    \\frac1{{n_h}}
    \\sum_{{i:Y_i\\in h}} \\Phi(x_i).
    $$

    The empirical Kernel SIR operator is

    $$
    \\widehat M_{{\\mathrm{{KSIR}}}}
    =
    \\sum_h \\hat p_h \\hat\\mu_h\\otimes \\hat\\mu_h.
    $$

    In this app, the finite-dimensional computation is done entirely from
    the centered kernel matrix.

    ### 3. Quantum Kernel SIR

    The quantum version replaces the classical RBF kernel with the Qiskit quantum kernel

    $$
    K_Q(x_i,x_j)
    =
    |\\langle \\phi(x_i)\\mid \\phi(x_j)\\rangle|^2,
    $$

    where

    $$
    |\\phi(x)\\rangle
    =
    U_\\phi(x)|0\\rangle^{{\\otimes q}}.
    $$

    Here, `ZZFeatureMap` with reps = {q_reps} is used as the quantum feature map.

    Therefore, this app is a genuine Kernel SIR pipeline in the following sense:

    $$
    X
    \\longrightarrow
    K_Q
    \\longrightarrow
    \\widehat M_{{\\mathrm{{KSIR}}}}
    \\longrightarrow
    Z_Q.
    $$

    The result should be interpreted as an exploratory Qiskit simulation, not as
    evidence of quantum advantage.
    """
)