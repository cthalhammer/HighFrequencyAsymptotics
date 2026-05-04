import numpy as np
import os
os.environ['MPLBACKEND'] = 'TkAgg'  # Try TkAgg backend first
import matplotlib.pyplot as plt




from scipy.sparse import diags
from scipy.sparse.linalg import eigs
import scipy.linalg



def compute_eigenvalues(f_func, a_func, eta_vals=None):
    """
    Compute eigenvalues for different eta values with custom function and scaling.
    
    Parameters:
    f_func: Function that takes (x, y) and returns the coefficient function
    scaling_factor: Scaling factor for the x/y coordinates in f_func
    eta_vals: Array of eta values to compute for (if None, uses default)
    """
    plt.clf()
    
    
    L = 10

    if eta_vals is None:
        eta_vals = np.exp(-np.arange(0, 4, 0.2))  # From 1 to ~0.001

        
    
        
    for eta in eta_vals:
        N = int(np.floor(50 * L / eta))
        dx = L / (N + 1)
        
        # Create grid points
        x = np.linspace(0, L, N + 2)
        x_half = 0.5 * (x[:-1] + x[1:])
        
        # Compute A values using the passed function and scaling
        A = f_func( x_half , x_half /eta)
        
        # Build tridiagonal matrix H using sparse format
        # Main diagonal: (A[i-1] + A[i]) / dx^2
        main_diag = (A[:-1] + A[1:]) / dx**2
        
        # Super and sub diagonals: -A[i] / dx^2
        off_diag = -A[1:-1] / dx**2
        
        # Create sparse tridiagonal matrix H
        # diags expects sequence of diagonals and sequence of offsets
        H = diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format='csr')
        
        # Compute eigenvalues
        matrix_size = H.shape[0]
        
        if matrix_size < 500:
            # For small matrices, use dense computation
            eigenvals, eigenvecs = np.linalg.eigh(H.toarray())
        else:
            # For large matrices, use efficient tridiagonal solver
            try:
                # Use the efficient tridiagonal eigenvalue solver
                eigenvals, eigenvecs = scipy.linalg.eigh_tridiagonal(main_diag, off_diag)
            except Exception:
                print("fail")
                # Fallback to sparse computation
                try:
                    k = min(100, matrix_size - 2)
                    eigenvals, eigenvecs = eigs(H, k=k, which='SM', return_eigenvectors=True)
                except Exception:
                    # Final fallback to dense computation
                    print("fail")
                    eigenvals, eigenvecs = np.linalg.eigh(H.toarray())
        
        eigenvals = np.real(eigenvals)  # Take real part
        eigenvecs = np.real(eigenvecs)  # Take real part of eigenvectors
        
        # Sort eigenvalues and eigenvectors
        sort_indices = np.argsort(eigenvals)
        eigenvals = eigenvals[sort_indices]
        eigenvecs = eigenvecs[:, sort_indices]
        
        # Check for edge localization
        def is_edge_localized(eigenvec, threshold=0.5):
            """
            Check if an eigenvector is localized at the edges.
            Returns True if more than threshold of the energy is in the first/last 20% of the domain.
            """
            n = len(eigenvec)
            edge_size = max(1, int(0.2 * n))  # First/last 20% of the domain
            
            # Energy in the edges vs total energy
            left_edge_energy = np.sum(eigenvec[:edge_size]**2)
            right_edge_energy = np.sum(eigenvec[-edge_size:]**2)
            total_energy = np.sum(eigenvec**2)
            
            edge_energy_fraction = (left_edge_energy + right_edge_energy) / total_energy
            return edge_energy_fraction > threshold
        
        # Classify eigenvalues by localization
        edge_mask = np.array([is_edge_localized(eigenvecs[:, i])
                              for i in range(len(eigenvals))])

        # Plot eigenvalues if matplotlib is available
        x_coord = np.log10(eta) * np.ones_like(eigenvals)
        y_coord = eigenvals * a_func(eta)**2

        # Bulk states: black dots
        plt.scatter(
            x_coord[~edge_mask], y_coord[~edge_mask],
            s=5, c='black', alpha=0.7
        )
        # Edge-localized states: red crosses
        plt.scatter(
            x_coord[edge_mask], y_coord[edge_mask],
            s=25, c='red', marker='x', linewidths=0.75, alpha=0.9
        )
    

    # Set labels and formatting
    plt.ylabel(r'$a_\eta^2 \lambda_\eta$', fontsize=12)
    plt.xlabel(r'$\log_{10}\eta$', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.title('Critical Eigenvalue Scaling Analysis')
    plt.ylim(0, 3)  
        
    # Add legend for color/marker coding
    from matplotlib.lines import Line2D
    bulk_handle = Line2D([0], [0], marker='o', color='w',
                         markerfacecolor='black', markersize=5,
                         label='Bulk states')
    edge_handle = Line2D([0], [0], marker='x', color='red',
                         linestyle='None', markersize=7,
                         label='Edge-localized states')
    plt.legend(handles=[bulk_handle, edge_handle], loc='upper right')
        
    # Show the plot interactively

    plt.show()
        
    # Also save the plot
    plt.savefig('eigenvalue_plot_subcritical.png', dpi=150, bbox_inches='tight')
    print("Plot also saved as 'eigenvalue_plot.png'")
    
    print("Eigenvalue computation completed!")

# Example usage with different functions and scaling:

def f(x, y):
    """Function f(x,y) = 2 + cos(x)*cos(y)"""
    theta = (1 + np.sqrt(5)) / 2  # Golden ratio
    return 2 +np.cos(x)**2+ np.cos(y)**2 * np.cos(theta * y)

def f_alternative(x, y):
    """Alternative function: f(x,y) = 3 + sin(x)*cos(y)"""
    theta = (1 + np.sqrt(5)) / 2  # Golden ratio
    return 3 + np.sin(np.pi * np.sin(y)) + np.cos(theta * y)

# Examples of how to use the new flexible interface:
def main():
    """Main function with default parameters"""
    a_func=lambda x: x**(1)

    compute_eigenvalues(f, a_func)

if __name__ == "__main__":
    # Default usage (same as original)
    main()
    
    # Usage with custom function and scaling:
    # compute_eigenvalues(f_alternative, scaling_factor=2.0)
    
    # Usage with custom eta values:
    # custom_etas = np.logspace(0, -3, 10)  # 10 points from 1 to 0.001
    # compute_eigenvalues(f_polynomial, scaling_factor=0.5, eta_vals=custom_etas)
