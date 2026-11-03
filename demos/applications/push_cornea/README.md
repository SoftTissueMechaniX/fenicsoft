# Push Cornea Demo

Identification of the material parameters of the cornea from an inflation test.

![push_cornea_diagram.svg](/_static/resources/push_cornea_diagram.svg)

The simulation (see image above) clamps the "wall" surface of the cornea (blue), gradually applies a uniform pressure on the bottom surface (red), and monitors the displacement of the apex point of the cornea (green) for each value of the pressure.

These values are compared to the experimental data, which gives the residual to minimise.

For each set of parameters the code solves the problem in residual form:

$$
\Pi \left(\underline{u}, \underline{v}\right) = \int_\Omega \mathbb{P}[\underline{u}] : \mathbb{F} [\underline{v}] \mathrm{d} V_0 + \int_{\partial \Omega_{\text{bottom}}} P \underline{n} \cdot J \mathbb{F}^{-1}[\underline{u}] \cdot \underline{v} \mathrm{d} \Gamma_0
$$

## Instructions

Each simulation is contained in the `main.py` file of its folder. Common code is stored in the `src/` folder.

Run the desired simulation directly from this directory.

```bash
./run_push_cornea.sh ${SIMULATION_TYPE} ${PLATFORM}
```

`SIMULATION_TYPE` can be one of the following:

- `svk_constant`
- `svk_linear`
- `svk_exponential`
- `hgo_constant`
- `hgo_linear`
- `hgo_exponential`

`PLATFORM` can be one of the following:

- `local`: run the python `main.py` file like usual.
- `docker`: will run the simulation inside a docker container. See the Asimov documentation for more details.

If `PLATFORM` is not specified, it defaults to `local`.

You can edit each `main.py` file to specify the settings. See `src/user_inputs.py` for configuration options.

## Simulation types

See the documentation entries on both material laws in order to know the expression of their stress-strain potentials.

### SVK

The cornea follows the SVK model: only $\mu$ is optimised ($\lambda$ is not, because the material is nearly incompressible: $\lambda \gg \mu$ and $\lambda \propto \mu$).

With a gradient, the optimised parameters are $\mu_{\text{bot}}$ and $\mu_{\text{top}}$: the values of $\mu$ on the bottom and top surfaces respectively.

### HGO

The cornea follows the HGO model: $k_1$ and $k_2$ are optimised.

With a gradient, the optimised parameters are $k_{1, \text{bot}}$ and $k_{1, \text{top}}$: the values of $k_1$ on the bottom and top surfaces respectively.


## Gradients

For each material law, a parameter can follow a gradient instead of being constant.

![gradient_cornea_diagram.svg](/_static/resources/gradient_cornea_diagram.svg)

The gradient on the cornea mesh is defined by the boundary conditions $g = 0$ on the bottom face (blue) and $g = 1$ on the top face (red), and by solving with FEM

$$
\Delta g_{\text{linear}} = 0
$$

whose weak form is

$$
\Pi = \int_\Omega \underline{\nabla g_{\text{linear}}} \cdot \underline{\nabla g_{\text{test}}} \mathrm{d} V_0
$$

## References

References of the two images of this folder.

### Image WQ

```bibtex
@article{Elsheikh2007CornealBiomechanicsAge,
  author    = {Elsheikh, A. and Wang, D. and Brown, M. and Rama, P. and Campanelli, M. and Pye, D.},
  title     = {Assessment of corneal biomechanical properties and their variation with age},
  journal   = {Current Eye Research},
  year      = {2007},
  volume    = {32},
  number    = {1},
  pages     = {11--19}
}
```


### Image JMA (currently used)

```bibtex
@article{Memmi2026CornealBiomechanics,
  author    = {Memmi, B. and Wu, Q. and Borderie, V. and Allain, J. M.},
  title     = {Assessment of Human Corneal Biomechanical Properties After Refractive Surgery With Inflation Test Using Optical Coherence Tomography},
  journal   = {Journal of Refractive Surgery},
  year      = {2026},
  volume    = {42},
  number    = {1},
  pages     = {e64--e70},
  month     = jan,
  doi       = {10.3928/1081597X-20251202-03},
  pmid      = {41525093},
  note      = {Epub 2026 Jan 1}
}
```

### Other

Data extracted from image using [WebPlotDigitizer 4](https://apps.automeris.io/wpd4/).

CITE USING:

```bibtex
@software{WebPlotDigitizer,
    author = {Ankit Rohatgi},
    title = {WebPlotDigitizer},
    url = {https://apps.automeris.io/wpd4/},
    version = {4.8},
}
```
