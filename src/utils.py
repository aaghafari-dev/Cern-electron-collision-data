#Shared helper functions
"""
utils.py
Shared helper functions used across notebook. 
These functions include mathematical computations and
data processing utilities."""


from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

#2π-uniformity check — spot detector non-uniformities or sector effects.
def delta_phi(phi_a, phi_b):
    """ The function delta_phi computes the angular difference
    between two angles phi_a and phi_b within the range [-π, π]. 
    Then it returns this difference.

    Args: 
        phi_a: angle a in radians
        phi_b: angle b in radians
    
    Returns: difference between phi_a and phi_b in range [-π, π]."""
    
    d = phi_a - phi_b
    d = (d + np.pi) % (2*np.pi) - np.pi
    return d

def delta_r(eta_a, phi_a, eta_b, phi_b):
    """The function delta_r computes the spatial separation
    between two points in the η-φ space.
    Compute ΔR = sqrt((Δη)^2 + (Δφ)^2).
    Args:
        eta_a: pseudorapidity of point a
        phi_a: azimuthal angle of point a in radians
        eta_b: pseudorapidity of point b
        phi_b: azimuthal angle of point b in radians
    
    Returns: ΔR between point a and point b i.e. sqrt((Δη)^2 + (Δφ)^2)."""
    
    dphi = delta_phi(phi_a, phi_b)
    deta = eta_a - eta_b
    return np.sqrt(deta**2 + dphi**2)
