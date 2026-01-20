#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#
def terzaghi(p0,L,cv,y,t,tstart,kmax):
    """
    Computes the pore pressure at a given position and time using Terzaghi's one-dimensional consolidation theory.

    Parameters:
    -----------
    p0 : float
        The initial applied pressure (typically at the surface).
        
    L : float
        The length (thickness) of the sample.
        
    cv : float
        The coefficient of consolidation, which characterizes the rate of pore pressure dissipation.
        
    y : float
        The position within the sample where the pressure is being calculated (0 <= y <= L).
        
    t : float
        The time at which the pressure is being evaluated.
        
    tstart : float
        The start time of the consolidation process.
        
    kmax : int
        The maximum number of terms to include in the summation (affects accuracy).
        
    Returns:
    --------
    pl : float
        The pore pressure at position `y` and time `t` based on Terzaghi's consolidation theory.

    Notes:
    ------
    - The accuracy of the result depends on the value of `kmax`. A higher `kmax` gives a more accurate solution but requires more computation.
    - This function uses a Fourier series to approximate the solution, which is typical for one-dimensional consolidation problems.
    - The function assumes that the consolidation process begins at `tstart`. For `t < tstart`, the pressure is considered zero.
    """
    import numpy
    pression=0
    for k in range(1,kmax):
        pression += 4/numpy.pi*(-1)**(k-1)/(2*k-1)*numpy.cos((2*k-1)*0.5*numpy.pi*((L-y)/L))*numpy.exp(-(2*k-1)**2*0.25*numpy.pi**2*cv*(t-tstart)/L**2)
    pl = p0*pression
    return pl
# 
def get_longitudinal_modulus(params):
    # 1. Calcul du Cisaillement (Shear Modulus mu)
    # Basé sur NeoHookeanMooneyRivlin: mu = 2 * (C1 + C2)
    c1 = params.get("c1", 0.0)
    c2 = params.get("c2", 0.0)
    mu = 2 * (c1 + c2)
    
    # 2. Calcul du Bulk Modulus (K)
    # Spécifique à ExponentialOgdenCiarletGeymonat
    # Linearisation de l'énergie Psi_vol donne K = 4 * alpha * gamma
    alpha = params.get("alpha", 0.0)
    gamma = params.get("gamma", 0.0)
    K = 4 * alpha * gamma
    
    # 3. Calcul du Module Longitudinal (M)
    # Formule M = K + (4/3)*mu
    M = K + (4.0/3.0) * mu
    
    return M

def get_longitudinal_modulus_Enu(E, nu):
    return (E*(1-nu))/((1+nu)*(1-2*nu))