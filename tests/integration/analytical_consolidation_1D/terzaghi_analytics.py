#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#

import numpy
import dolfin

class TerzaghiExpression(dolfin.UserExpression):
    def __init__(self, p0, L, cv, t, tstart, kmax, **kwargs):
        super().__init__(**kwargs)
        self.p0 = p0
        self.L = L
        self.cv = cv
        self.t = t
        self.tstart = tstart
        self.kmax = kmax
    def eval(self, value, x):
        # Map x[0] (length direction) to 'y' in Terzaghi formula
        # Assuming flow is along X-axis (Left=0 to Right=L)
        y = x[0] 
        # Handle time <= tstart
        if self.t <= self.tstart:
            value[0] = 0.0
            return
        # Terzaghi Summation
        pression = 0.0
        pi = numpy.pi
        # Optimization: Precompute common terms
        tv_factor = self.cv * (self.t - self.tstart) / (self.L**2)
        geom_factor = (self.L - y) / self.L
        for k in range(1, self.kmax):
            # Term index
            m = 2 * k - 1
            M = m * 0.5 * pi
            term = (4.0 / pi) * ((-1)**(k-1)) / m
            term *= numpy.cos(M * geom_factor)
            term *= numpy.exp(-(m**2) * (pi**2) * 0.25 * tv_factor)
            pression += term
        value[0] = self.p0 * pression

    def value_shape(self):
        return ()