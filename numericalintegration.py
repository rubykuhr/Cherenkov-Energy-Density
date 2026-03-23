# -*- coding: utf-8 -*-
"""
General Physics: Cherenkov radiation energy density
-----------------------------------------------------------------

Author: Ruby Kuhr
        The University of Manchester 
        3rd Year Physics Student
------------------------------------

Date: March 2026
----------------

This code calculates a value for the energy density of the Cherenkov radiation
emmitted in air, including the error due to the midpoint numerical integration 
approach. To calculate for a different medium the following variables need to
be changed according to the equations for that medium; refractive_index,
refractive_index_1st_derivative, refractive_index_2nd_derivative.

The refractive index equation used here is for the x-ray regime in air.

This code uses SI units.

"""
## Imports
import numpy as np

## Global Variables
# Constants for calculation
CHARGE = 1.6 * (10**-19) # C
PERMEABILITY = 4*np.pi * (10**-7) # H/m
C = 299792458 # m/s
NUMBER_DENSITY_OF_AIR = 2.5 * (10 ** 25)
ELECTRON_RADIUS = 2.828 * (10 ** - 15) # m
ATOMIC_SCATTERING_FACTOR = 7 # number electrons per atom || assuming nitrogen
PHOTON_SPEED = 0.9997*C # m/s || in air
PARTICLE_SPEED = 0.9999 # c
BETA = 1/PARTICLE_SPEED # this is technically 1/beta
CONSTANTS = PERMEABILITY*(CHARGE**2)/(4*np.pi) # constants of the integration
N = 1000000 # number of intervals

# Integration limits - code works best for limits within 5 orders of each other
LOWER_LIMIT = 10e14 # rad/s
UPPER_LIMIT = 10e17 # rad/s

## Functions
def integration():
    """
    This function calculates the energy density using the Frank-Tamm formula.
    First the Frank-Tamm function is defined, as well as the width of the
    numerical integration slices. Then the energy density is calculated, and
    the absolute value is taken to ensure the value is positive (since
    Frank-Tamm returns the energy lost by the particle).

    Returns
    -------
    result : result of the numerical integration (float)

    """
    x = np.linspace(UPPER_LIMIT, LOWER_LIMIT, N-1) # rad/s
    delta_x = (UPPER_LIMIT-LOWER_LIMIT)/N #width of integration slices
    photon_wavelength = (2*np.pi*PHOTON_SPEED)/(x) # m
    delta = (NUMBER_DENSITY_OF_AIR*ELECTRON_RADIUS*(photon_wavelength**2)
             *ATOMIC_SCATTERING_FACTOR) / (2*np.pi)
    refractive_index = 1 - delta
    function = CONSTANTS*x*(1-((BETA**2)/(refractive_index**2)))
    result = abs(sum(function*delta_x))
    return result

def integration_error():
    """
    This function calculates the energy on the value obtained in the numerical
    integration due to the use of the midpoint rule. To reduce the error, a
    larger value of N can be specified before running the program.

    Returns
    -------
    error : error on the value obtained in the numerical integration (float)

    """
    x = np.linspace(UPPER_LIMIT, LOWER_LIMIT, N-1) # rad/s
    photon_wavelength = (2*np.pi*PHOTON_SPEED)/(x) # m
    delta = (NUMBER_DENSITY_OF_AIR*ELECTRON_RADIUS*(photon_wavelength**2)
             *ATOMIC_SCATTERING_FACTOR) / (2*np.pi)
    refractive_index = 1 - delta
    refractive_index_1st_derivative = (-2*NUMBER_DENSITY_OF_AIR*
        ELECTRON_RADIUS*photon_wavelength*ATOMIC_SCATTERING_FACTOR)/(2*np.pi)
    refractive_index_2nd_derivative = (-2*NUMBER_DENSITY_OF_AIR*
        ELECTRON_RADIUS*ATOMIC_SCATTERING_FACTOR)/(2*np.pi)

    function_2nd_derivative_numerator = 2*CONSTANTS*BETA**2*(x*
        refractive_index*refractive_index_2nd_derivative
        +2*refractive_index*refractive_index_1st_derivative
        -3*x*(refractive_index_1st_derivative**2))
    function_2nd_derivative_denominator = refractive_index**4
    function_2nd_derivative = (function_2nd_derivative_numerator /
                               function_2nd_derivative_denominator)
    maxima = np.abs(max(function_2nd_derivative))
    error = maxima*(UPPER_LIMIT-LOWER_LIMIT)/(24*(N**2))
    return error

# Main
energy_density = integration()
energy_density_error = integration_error()

print("The energy density of the Cherenkov energy released by the Flash when ",
      f"he moves at {PARTICLE_SPEED}C is {energy_density:.5g} ± "
      f"{energy_density_error:.5g} J/m .")
