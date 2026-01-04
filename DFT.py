# figures_paper5_corrected.py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
from scipy import special
import networkx as nx

plt.rcParams.update({
    'font.size': 10,
    'mathtext.fontset': 'stix',
    'font.family': 'STIXGeneral'
})

# Figure 1: Hyperbolic Geometry and Spectral Theory - CORRECTED
def figure1_hyperbolic_geometry():
    fig = plt.figure(figsize=(15, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig)
    
    # (a) Poincaré disk model
    ax1 = fig.add_subplot(gs[0, 0])
    theta = np.linspace(0, 2*np.pi, 100)
    circle = np.exp(1j*theta)
    ax1.plot(np.real(circle), np.imag(circle), 'k-', linewidth=2)
    
    # Geodesics (red arcs)
    for r in [0.3, 0.6, 0.9]:
        center = 1.5*r
        radius = np.sqrt(1 + center**2)
        theta_g = np.linspace(-np.pi/3, np.pi/3, 50)
        x_g = center + radius * np.cos(theta_g)
        y_g = radius * np.sin(theta_g)
        ax1.plot(x_g, y_g, 'r-', alpha=0.7)
    
    # Equidistant curves (blue circles)
    for d in [0.2, 0.5, 0.8]:
        radius_eq = d
        circle_eq = radius_eq * np.exp(1j*theta)
        ax1.plot(np.real(circle_eq), np.imag(circle_eq), 'b--', alpha=0.6)
    
    ax1.set_aspect('equal')
    ax1.set_xlim(-1.1, 1.1)
    ax1.set_ylim(-1.1, 1.1)
    ax1.set_title('(a) Poincaré Disk Model\nGeodesics and Equidistant Curves')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    
    # (b) Volume growth comparison
    ax2 = fig.add_subplot(gs[0, 1])
    R = np.linspace(0, 5, 100)
    V_euclidean = R**2  # 2D Euclidean
    V_hyperbolic = np.sinh(R)**2  # 2D Hyperbolic
    
    ax2.plot(R, V_euclidean, 'b-', label='Euclidean $R^2$', linewidth=2)
    ax2.plot(R, V_hyperbolic, 'r-', label='Hyperbolic $\\sinh^2(R)$', linewidth=2)
    ax2.set_xlabel('Radius R')
    ax2.set_ylabel('Volume V(R)')
    ax2.set_title('(b) Volume Growth Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # (c) Geodesic flow and horocycles
    ax3 = fig.add_subplot(gs[1, 0])
    t = np.linspace(-2, 2, 50)
    for y0 in [0.2, 0.5, 1.0]:
        x = t
        y = y0 * np.ones_like(t)
        ax3.plot(x, y, 'g-', alpha=0.7)
    
    # Horocycles
    theta_h = np.linspace(0, 2*np.pi, 100)
    for r_h in [0.3, 0.6]:
        x_h = r_h * np.cos(theta_h)
        y_h = 1 + r_h * np.sin(theta_h)
        ax3.plot(x_h, y_h, 'm--', alpha=0.6)
    
    ax3.set_aspect('equal')
    ax3.set_xlim(-2, 2)
    ax3.set_ylim(0, 2)
    ax3.set_title('(c) Geodesic Flow and Horocycles')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    
    # (d) Correlation decay
    ax4 = fig.add_subplot(gs[1, 1])
    r = np.linspace(0.1, 5, 100)
    corr_euclidean = np.exp(-r) / np.sqrt(r + 1e-10)
    corr_hyperbolic = np.exp(-1.5*r) * (r + 1)**(-0.5)
    
    ax4.plot(r, corr_euclidean, 'b-', label='Euclidean', linewidth=2)
    ax4.plot(r, corr_hyperbolic, 'r-', label='Hyperbolic', linewidth=2)
    ax4.set_xlabel('Distance r')
    ax4.set_ylabel('Correlation G(r)')
    ax4.set_title('(d) Correlation Decay Comparison')
    ax4.legend()
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    # (e) Spectral density - FIXED VERSION
    ax5 = fig.add_subplot(gs[2, 0])
    lambda_vals = np.linspace(0.5, 10, 100)  # Start above 0.25 to avoid sqrt of negative
    
    # Euclidean spectral density (d=3)
    rho_euclidean = lambda_vals**0.5
    
    # CORRECTED Hyperbolic spectral density for H^3 (d=3)
    # Using proper Plancherel measure for hyperbolic space H^3
    rho = 1  # (d-1)/2 for d=3
    # For H^3, the spectral density is proportional to λ^2
    rho_hyperbolic = (lambda_vals**2 / (4 * np.pi**2))
    
    ax5.plot(lambda_vals, rho_euclidean, 'b-', label='Euclidean ($d=3$)', linewidth=2)
    ax5.plot(lambda_vals, rho_hyperbolic, 'r-', label='Hyperbolic ($\\mathbb{H}^3$)', linewidth=2)
    ax5.axvline(x=rho**2, color='k', linestyle='--', alpha=0.7, label='$\\lambda_0 = (d-1)^2/4$')
    ax5.set_xlabel('Eigenvalue $\\lambda$')
    ax5.set_ylabel('Spectral Density $\\rho(\\lambda)$')
    ax5.set_title('(e) Spectral Density Comparison')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # (f) Hierarchical embedding - FIXED VERSION
    ax6 = fig.add_subplot(gs[2, 1])
    
    # Create a tree structure
    G = nx.balanced_tree(2, 4)
    
    # Use spring layout with hyperbolic transformation
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # Convert to polar coordinates for hyperbolic-like embedding
    nodes = list(pos.keys())
    x = np.array([pos[node][0] for node in nodes])
    y = np.array([pos[node][1] for node in nodes])
    
    # Transform to create hyperbolic-like effect using Poincaré disk projection
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    
    # Poincaré disk projection: map Euclidean to hyperbolic coordinates
    r_hyperbolic = np.tanh(r/2)  # Proper Poincaré disk transformation
    
    x_hyp = r_hyperbolic * np.cos(theta)
    y_hyp = r_hyperbolic * np.sin(theta)
    
    pos_hyp = {nodes[i]: (x_hyp[i], y_hyp[i]) for i in range(len(nodes))}
    
    # Draw with hyperbolic aesthetics
    nx.draw(G, pos_hyp, ax=ax6, node_size=50, node_color='purple', 
            edge_color='gray', alpha=0.8, width=1.5, 
            with_labels=False)
    
    # Add hyperbolic circle boundary
    boundary = plt.Circle((0, 0), 1, fill=False, color='black', linestyle='-', linewidth=2)
    ax6.add_artist(boundary)
    
    ax6.set_aspect('equal')
    ax6.set_xlim(-1.1, 1.1)
    ax6.set_ylim(-1.1, 1.1)
    ax6.set_title('(f) Optimal Hierarchical Embedding\nin Hyperbolic Space')
    ax6.axis('off')
    
    plt.tight_layout()
    plt.savefig('figure1_hyperbolic_geometry.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure1_hyperbolic_geometry.pdf', bbox_inches='tight')  # Vector format
    plt.close()

# Figure 2: Gauge Theory and Characteristic Classes
def figure2_gauge_theory():
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # (a) Principal fiber bundle
    ax1 = fig.add_subplot(gs[0, 0], projection='3d')
    
    # Base manifold (S^2)
    u = np.linspace(0, 2*np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax1.plot_wireframe(x, y, z, alpha=0.3, color='blue', linewidth=0.5)
    
    # Fibers (vertical lines)
    for phi in [0, np.pi/2, np.pi, 3*np.pi/2]:
        z_fiber = np.linspace(-1, 1, 10)
        x_fiber = 0.3 * np.cos(phi) * np.ones_like(z_fiber)
        y_fiber = 0.3 * np.sin(phi) * np.ones_like(z_fiber)
        ax1.plot(x_fiber, y_fiber, z_fiber, 'r-', linewidth=2, alpha=0.7)
    
    ax1.set_title('(a) Principal Fiber Bundle Structure')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    
    # (b) Wilson loops
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Create loops on a lattice
    x, y = np.meshgrid(np.arange(0, 4), np.arange(0, 4))
    ax2.scatter(x, y, color='black', s=30)
    
    # Wilson loops
    loops = [
        [(0,0), (1,0), (1,1), (0,1), (0,0)],
        [(2,1), (3,1), (3,2), (2,2), (2,1)],
        [(1,2), (2,2), (2,3), (1,3), (1,2)]
    ]
    
    colors = ['red', 'blue', 'green']
    for i, loop in enumerate(loops):
        loop_x = [p[0] for p in loop]
        loop_y = [p[1] for p in loop]
        ax2.plot(loop_x, loop_y, color=colors[i], linewidth=3, alpha=0.8,
                label=f'$W_{i+1}$' if i < 2 else '')
    
    ax2.set_xlim(-0.5, 3.5)
    ax2.set_ylim(-0.5, 3.5)
    ax2.set_aspect('equal')
    ax2.set_title('(b) Wilson Loops and Holonomy')
    ax2.legend()
    
    # (c) Curvature distribution
    ax3 = fig.add_subplot(gs[0, 2])
    
    x = np.linspace(-2, 2, 50)
    y = np.linspace(-2, 2, 50)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-(X**2 + Y**2)) * (X**2 - Y**2)  # Curvature-like distribution
    
    contour = ax3.contourf(X, Y, Z, levels=20, cmap='RdBu_r')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_title('(c) Curvature 2-Form Distribution')
    plt.colorbar(contour, ax=ax3)
    
    # (d) Characteristic classes
    ax4 = fig.add_subplot(gs[1, 0])
    
    # Chern class illustration
    t = np.linspace(0, 4*np.pi, 100)
    chern = 1 + 0.5*t + 0.1*t**2  # c(E) = 1 + c₁ + c₂ + ...
    
    ax4.plot(t, chern, 'b-', linewidth=2, label='Chern class $c(E)$')
    ax4.plot(t, 1 + 0.5*t, 'r--', label='First Chern class $c_1(E)$')
    ax4.plot(t, 1 + 0.1*t**2, 'g--', label='Second Chern class $c_2(E)$')
    
    ax4.set_xlabel('Parameter t')
    ax4.set_ylabel('Characteristic Class')
    ax4.set_title('(d) Characteristic Classes')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # (e) Yang-Mills gradient flow
    ax5 = fig.add_subplot(gs[1, 1])
    
    t = np.linspace(0, 10, 100)
    instanton = 1/np.cosh(t-5)**2
    anti_instanton = -1/np.cosh(t-5)**2
    
    ax5.plot(t, instanton, 'r-', linewidth=2, label='Instanton')
    ax5.plot(t, anti_instanton, 'b-', linewidth=2, label='Anti-instanton')
    ax5.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax5.set_xlabel('Time t')
    ax5.set_ylabel('Topological Charge Density')
    ax5.set_title('(e) Yang-Mills Instantons')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # (f) Gauge transformation structure
    ax6 = fig.add_subplot(gs[1, 2], projection='3d')
    
    x = np.linspace(-1, 1, 20)
    y = np.linspace(-1, 1, 20)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(2*np.pi*X) * np.cos(2*np.pi*Y)
    
    ax6.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_zlabel('g(x)')
    ax6.set_title('(f) Gauge Transformation Structure')
    
    plt.tight_layout()
    plt.savefig('figure2_gauge_theory.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure2_gauge_theory.pdf', bbox_inches='tight')
    plt.close()

# Figure 3: Multiscale Analysis and RG Flow
def figure3_multiscale_rg():
    fig = plt.figure(figsize=(15, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig)
    
    # (a) Wavelet multiscale decomposition
    ax1 = fig.add_subplot(gs[0, 0])
    
    x = np.linspace(0, 10, 1000)
    
    # Original signal
    signal = (np.sin(x) + 0.5*np.sin(3*x) + 0.2*np.sin(10*x) + 
              0.1*np.random.normal(0, 0.1, len(x)))
    
    # Approximate scales
    coarse = np.sin(x)  # Low frequency
    medium = 0.5*np.sin(3*x)  # Medium frequency
    fine = 0.2*np.sin(10*x) + 0.1*np.random.normal(0, 0.1, len(x))  # High frequency + noise
    
    ax1.plot(x, signal, 'k-', alpha=0.8, label='Original Signal', linewidth=1)
    ax1.plot(x, coarse, 'r-', label='Coarse Scale', linewidth=2)
    ax1.plot(x, medium, 'g-', label='Medium Scale', linewidth=2)
    ax1.plot(x, fine, 'b-', label='Fine Scale', linewidth=1)
    
    ax1.set_xlabel('Position x')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('(a) Wavelet Multiscale Decomposition')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # (b) Renormalization group flow
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Create RG flow diagram
    g1 = np.linspace(0, 2, 20)
    g2 = np.linspace(0, 2, 20)
    G1, G2 = np.meshgrid(g1, g2)
    
    # Beta functions (simplified)
    beta1 = -0.5*G1 + 0.3*G1*G2
    beta2 = -G2 + 0.5*G1**2
    
    # Plot flow
    ax2.streamplot(G1, G2, beta1, beta2, density=1.5, color='blue', linewidth=1, arrowsize=1.5)
    
    # Fixed points
    ax2.scatter([0, 0.8, 1.5], [0, 0.6, 0.2], color='red', s=100, zorder=5)
    ax2.text(0.1, 0.1, 'Gaussian FP', fontsize=10)
    ax2.text(0.9, 0.7, 'Wilson-Fisher FP', fontsize=10)
    ax2.text(1.6, 0.3, 'UV FP', fontsize=10)
    
    ax2.set_xlabel('Coupling $g_1$')
    ax2.set_ylabel('Coupling $g_2$')
    ax2.set_title('(b) Renormalization Group Flow')
    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, 2)
    
    # (c) Beta functions
    ax3 = fig.add_subplot(gs[1, 0])
    
    g = np.linspace(0.1, 3, 100)
    
    # Different beta functions
    beta_af = -g**2  # Asymptotic freedom
    beta_ir = g*(1-g)  # IR fixed point
    beta_marginal = 0.1*g**3  # Marginal
    
    ax3.plot(g, beta_af, 'r-', linewidth=2, label='Asymptotic Freedom')
    ax3.plot(g, beta_ir, 'b-', linewidth=2, label='IR Fixed Point')
    ax3.plot(g, beta_marginal, 'g--', linewidth=2, label='Marginal')
    ax3.axhline(0, color='k', linestyle='-', alpha=0.3)
    
    ax3.set_xlabel('Coupling g')
    ax3.set_ylabel('Beta Function $\\beta(g)$')
    ax3.set_title('(c) Beta Functions for Universality Classes')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # (d) Scale-dependent correlation functions
    ax4 = fig.add_subplot(gs[1, 1])
    
    r = np.linspace(0.1, 5, 100)
    
    # Different correlation behaviors
    critical = r**(-0.8)  # Critical power law
    massive = np.exp(-r)/np.sqrt(r)  # Massive exponential
    crossover = r**(-0.8) * np.exp(-0.3*r)  # Crossover
    
    ax4.plot(r, critical, 'r-', linewidth=2, label='Critical $G(r) \\sim r^{-(d-2+\\eta)}$')
    ax4.plot(r, massive, 'b-', linewidth=2, label='Massive $G(r) \\sim e^{-mr}r^{-(d-1)/2}$')
    ax4.plot(r, crossover, 'g-', linewidth=2, label='Crossover')
    
    ax4.set_xlabel('Distance r')
    ax4.set_ylabel('Correlation G(r)')
    ax4.set_title('(d) Scale-Dependent Correlation Functions')
    ax4.set_yscale('log')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # (e) Critical exponents
    ax5 = fig.add_subplot(gs[2, 0])
    
    universality_classes = ['Mean Field', 'Ising 2D', 'Ising 3D', 'XY 3D']
    eta = [0, 0.25, 0.036, 0.038]  # Anomalous dimension
    nu = [0.5, 1, 0.63, 0.67]  # Correlation length exponent
    
    x_pos = np.arange(len(universality_classes))
    width = 0.35
    
    ax5.bar(x_pos - width/2, eta, width, label='$\\eta$', alpha=0.8)
    ax5.bar(x_pos + width/2, nu, width, label='$\\nu$', alpha=0.8)
    
    ax5.set_xlabel('Universality Class')
    ax5.set_ylabel('Critical Exponent')
    ax5.set_title('(e) Critical Exponents')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(universality_classes)
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # (f) Finite-size scaling
    ax6 = fig.add_subplot(gs[2, 1])
    
    L = np.array([10, 20, 50, 100, 200])  # System sizes
    T = np.linspace(2.0, 3.0, 50)  # Temperature near critical
    
    # Finite-size scaling function
    for i, size in enumerate(L):
        scaling_var = (T - 2.26) * size**(1/0.63)  # Using 3D Ising exponents
        susceptibility = size**(2-0.036) * (1 + np.tanh(scaling_var))**2  # Approximate form
        ax6.plot(T, susceptibility, label=f'L={size}', linewidth=2)
    
    ax6.set_xlabel('Temperature T')
    ax6.set_ylabel('Susceptibility $\\chi$')
    ax6.set_title('(f) Finite-Size Scaling Analysis')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figure3_multiscale_rg.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure3_multiscale_rg.pdf', bbox_inches='tight')
    plt.close()

# Figure 4: Stochastic Processes and SPDEs
def figure4_stochastic_processes():
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # (a) Lévy process paths
    ax1 = fig.add_subplot(gs[0, 0])
    
    t = np.linspace(0, 10, 1000)
    
    # Brownian motion
    np.random.seed(42)  # For reproducibility
    brownian = np.cumsum(np.random.normal(0, 0.1, len(t)))
    
    # Lévy process (with jumps)
    levy = brownian.copy()
    jump_times = [2.3, 5.1, 7.8]
    jump_sizes = [1.5, -0.8, 2.1]
    
    for time, size in zip(jump_times, jump_sizes):
        idx = np.argmin(np.abs(t - time))
        levy[idx:] += size
    
    ax1.plot(t, brownian, 'b-', linewidth=2, label='Brownian Motion')
    ax1.plot(t, levy, 'r-', linewidth=2, label='Lévy Process')
    
    # Mark jumps
    for time, size in zip(jump_times, jump_sizes):
        idx = np.argmin(np.abs(t - time))
        ax1.plot(t[idx], levy[idx], 'ro', markersize=8)
    
    ax1.set_xlabel('Time t')
    ax1.set_ylabel('X(t)')
    ax1.set_title('(a) Lévy Process Paths')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # (b) Heavy-tailed distributions
    ax2 = fig.add_subplot(gs[0, 1])
    
    x = np.linspace(-5, 5, 1000)
    
    # Distributions
    gaussian = np.exp(-x**2/2)/np.sqrt(2*np.pi)
    cauchy = 1/(np.pi*(1 + x**2))  # Alpha-stable with alpha=1
    stable_1_5 = np.exp(-np.abs(x)**1.5)  # Approximation
    
    ax2.plot(x, gaussian, 'b-', linewidth=2, label='Gaussian ($\\alpha=2$)')
    ax2.plot(x, cauchy, 'r-', linewidth=2, label='Cauchy ($\\alpha=1$)')
    ax2.plot(x, stable_1_5/np.max(stable_1_5), 'g-', linewidth=2, label='Stable ($\\alpha=1.5$)')
    
    ax2.set_xlabel('x')
    ax2.set_ylabel('Probability Density')
    ax2.set_title('(b) Heavy-Tailed Distributions')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # (c) SPDE solutions
    ax3 = fig.add_subplot(gs[0, 2])
    
    x = np.linspace(0, 10, 100)
    t = np.linspace(0, 5, 50)
    X, T = np.meshgrid(x, t)
    
    # Stochastic field (simplified)
    np.random.seed(42)
    Z = np.sin(X) * np.exp(-0.2*T) + 0.3*np.random.normal(0, 1, X.shape) * np.exp(-0.1*T)
    
    contour = ax3.contourf(X, T, Z, levels=20, cmap='viridis')
    ax3.set_xlabel('Position x')
    ax3.set_ylabel('Time t')
    ax3.set_title('(c) SPDE Solution $\\phi(x,t)$')
    plt.colorbar(contour, ax=ax3)
    
    # (d) Invariant measures
    ax4 = fig.add_subplot(gs[1, 0])
    
    phi = np.linspace(-2, 2, 1000)
    
    # Double-well potential and Gibbs measure
    V = (phi**2 - 1)**2  # Double-well
    gibbs = np.exp(-V/0.1)  # Gibbs measure at low temperature
    gibbs_highT = np.exp(-V/1.0)  # Gibbs measure at high temperature
    
    ax4.plot(phi, V, 'k-', linewidth=2, label='Potential $V(\\phi)$')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(phi, gibbs, 'r-', linewidth=2, label='Gibbs (low T)', alpha=0.7)
    ax4_twin.plot(phi, gibbs_highT, 'b-', linewidth=2, label='Gibbs (high T)', alpha=0.7)
    
    ax4.set_xlabel('Field $\\phi$')
    ax4.set_ylabel('Potential V')
    ax4_twin.set_ylabel('Probability Density')
    ax4.set_title('(d) Invariant Measures')
    ax4.legend(loc='upper left')
    ax4_twin.legend(loc='upper right')
    
    # (e) Large deviations
    ax5 = fig.add_subplot(gs[1, 1])
    
    # Rate function for sample mean
    m = np.linspace(-1.5, 1.5, 100)
    I = 0.5*(m**2 + m**4)  # Simplified rate function
    
    ax5.plot(m, I, 'b-', linewidth=2)
    ax5.set_xlabel('Sample Mean m')
    ax5.set_ylabel('Rate Function I(m)')
    ax5.set_title('(e) Large Deviation Rate Function')
    ax5.grid(True, alpha=0.3)
    
    # (f) Stochastic resonance
    ax6 = fig.add_subplot(gs[1, 2])
    
    noise_var = np.linspace(0.1, 2, 50)
    SNR = 1/(1 + noise_var) * np.exp(-1/(2*noise_var))  # Simplified stochastic resonance curve
    
    ax6.plot(noise_var, SNR, 'r-', linewidth=2)
    ax6.set_xlabel('Noise Variance $\\sigma^2$')
    ax6.set_ylabel('Signal-to-Noise Ratio')
    ax6.set_title('(f) Stochastic Resonance')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figure4_stochastic_processes.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure4_stochastic_processes.pdf', bbox_inches='tight')
    plt.close()

# Figure 5: Noncommutative Geometry and Higher Categories
def figure5_ncg_higher_categories():
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # (a) Spectral triple
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Represent spectral triple components
    components = ['Algebra $\\mathcal{A}$', 'Hilbert Space $\\mathcal{H}$', 'Dirac Operator D']
    values = [1, 1, 1]
    
    ax1.bar(components, values, color=['red', 'blue', 'green'], alpha=0.7)
    ax1.set_ylabel('Mathematical Structure')
    ax1.set_title('(a) Spectral Triple Components')
    
    # Add commutator visualization
    x_comm = [0.5, 1.5, 2.5]
    y_comm = [0.8, 0.8, 0.8]
    ax1.scatter(x_comm, y_comm, color='black', s=100, zorder=5)
    for i, txt in enumerate(['[D,a] bounded']):
        ax1.annotate(txt, (x_comm[i], y_comm[i]), xytext=(0, 20), 
                    textcoords='offset points', ha='center')
    
    # (b) Quantum group braiding
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Yang-Baxter equation diagram
    nodes = [(0, 1), (1, 1), (2, 1)]
    
    for node in nodes:
        ax2.plot(node[0], node[1], 'ko', markersize=10)
    
    # Braiding
    ax2.plot([0.2, 1.8], [1.2, 0.8], 'r--', linewidth=2, alpha=0.7)
    ax2.plot([0.2, 1.8], [0.8, 1.2], 'r--', linewidth=2, alpha=0.7)
    
    ax2.text(1, 1.5, '$R_{12}R_{13}R_{23} = R_{23}R_{13}R_{12}$', 
             ha='center', fontsize=12)
    
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylim(0.5, 1.5)
    ax2.set_aspect('equal')
    ax2.set_title('(b) Quantum Group Braiding')
    ax2.axis('off')
    
    # (c) Cobordism
    ax3 = fig.add_subplot(gs[0, 2])
    
    # Simple cobordism diagram
    theta = np.linspace(0, 2*np.pi, 100)
    
    # Initial circle
    r1 = 0.3
    x1 = r1 * np.cos(theta) - 1
    y1 = r1 * np.sin(theta) + 0.5
    ax3.plot(x1, y1, 'b-', linewidth=2)
    
    # Final circles
    r2 = 0.2
    x2a = r2 * np.cos(theta) + 1
    y2a = r2 * np.sin(theta) + 0.8
    x2b = r2 * np.cos(theta) + 1
    y2b = r2 * np.sin(theta) + 0.2
    
    ax3.plot(x2a, y2a, 'r-', linewidth=2)
    ax3.plot(x2b, y2b, 'r-', linewidth=2)
    
    # Cobordism surface (simplified)
    x_surf = np.linspace(-0.8, 0.8, 20)
    y_surf = np.linspace(0, 1, 20)
    X, Y = np.meshgrid(x_surf, y_surf)
    Z = 0.3 * np.sin(np.pi*X) * (1-Y) + 0.2 * np.sin(2*np.pi*X) * Y
    
    ax3.contour(X, Y, Z, levels=5, colors='green', alpha=0.7)
    
    ax3.set_xlim(-1.5, 1.5)
    ax3.set_ylim(-0.5, 1.5)
    ax3.set_aspect('equal')
    ax3.set_title('(c) Cobordism in TQFT')
    ax3.axis('off')
    
    # (d) Gerbe connection
    ax4 = fig.add_subplot(gs[1, 0], projection='3d')
    
    # Base space
    u = np.linspace(0, 2*np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax4.plot_wireframe(x, y, z, color='blue', alpha=0.3, linewidth=0.5)
    
    # Gerbe data (2-forms as surfaces)
    u_gerbe = np.linspace(-0.3, 0.3, 10)
    v_gerbe = np.linspace(-0.3, 0.3, 10)
    U, V = np.meshgrid(u_gerbe, v_gerbe)
    
    # Place gerbe patches
    patches = [(0.5, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0)]
    for patch in patches:
        X_patch = U + patch[0]
        Y_patch = V + patch[1]
        Z_patch = 0.1 * np.sin(2*np.pi*U) * np.cos(2*np.pi*V) + patch[2]
        ax4.plot_surface(X_patch, Y_patch, Z_patch, alpha=0.6, color='red', linewidth=0)
    
    ax4.set_title('(d) Gerbe Connection Data')
    
    # (e) Higher category composition
    ax5 = fig.add_subplot(gs[1, 1])
    
    # Draw a simple 2-category diagram
    # Objects
    ax5.plot(0, 0, 'ko', markersize=15)
    ax5.plot(2, 0, 'ko', markersize=15)
    
    # 1-morphisms
    ax5.arrow(0.2, 0, 1.5, 0, head_width=0.05, head_length=0.1, fc='blue', ec='blue')
    ax5.text(1, 0.2, 'f', fontsize=14, ha='center')
    
    # 2-morphisms
    ax5.plot([0.5, 1.5], [0.1, 0.1], 'g-', linewidth=3, alpha=0.7)
    ax5.text(1, 0.3, '$\\alpha$', fontsize=12, ha='center')
    
    ax5.set_xlim(-0.5, 2.5)
    ax5.set_ylim(-0.5, 1)
    ax5.set_aspect('equal')
    ax5.set_title('(e) Higher Category Composition')
    ax5.axis('off')
    
    # (f) Infinity-category structure
    ax6 = fig.add_subplot(gs[1, 2])
    
    # Draw an infinity-category as a sequence of homotopies
    t = np.linspace(0, 2*np.pi, 100)
    
    # Base space
    x_base = np.cos(t)
    y_base = np.sin(t)
    ax6.plot(x_base, y_base, 'k-', linewidth=2)
    
    # Higher homotopies
    for i in range(1, 4):
        r = 1 + i*0.2
        x_higher = r * np.cos(t) + 0.1*i*np.sin(3*t)
        y_higher = r * np.sin(t) + 0.1*i*np.cos(3*t)
        ax6.plot(x_higher, y_higher, '--', linewidth=1, alpha=0.7)
    
    ax6.set_xlim(-2, 2)
    ax6.set_ylim(-2, 2)
    ax6.set_aspect('equal')
    ax6.set_title('(f) $(\infty,1)$-Category Structure')
    ax6.axis('off')
    
    plt.tight_layout()
    plt.savefig('figure5_ncg_higher_categories.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure5_ncg_higher_categories.pdf', bbox_inches='tight')
    plt.close()

# Generate all figures
if __name__ == "__main__":
    print("Generating Figure 1: Hyperbolic Geometry...")
    figure1_hyperbolic_geometry()
    
    print("Generating Figure 2: Gauge Theory...")
    figure2_gauge_theory()
    
    print("Generating Figure 3: Multiscale Analysis and RG Flow...")
    figure3_multiscale_rg()
    
    print("Generating Figure 4: Stochastic Processes...")
    figure4_stochastic_processes()
    
    print("Generating Figure 5: Noncommutative Geometry...")
    figure5_ncg_higher_categories()
    
    print("All figures generated successfully!")
