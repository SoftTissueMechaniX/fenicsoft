# Push Cornea Demo

Simulation about finding the material parameters of the cornea.

![push_cornea_diagram.svg](/_static/resources/push_cornea_diagram.svg)

The simulation (see image above) works by holding the "wall" surface of the cornea (blue), and gradually an uniform pressure on the bottom surface (red), and monitor the displacement of the apex point of the cornea (green) for each values of pressure.

These values are then compared to experimental data and a residual is then determined from it. 

For each set of parameters the code minimises the problem in res form:

$$
\Pi \left(\underline{u}, \underline{v}\right) = \int_\Omega \mathbb{P}[\underline{u}] : \mathbb{F} [\underline{v}] \mathrm{d} V_0 + \int_{\partial \Omega_{\text{top}}} P \underline{n} \cdot J \mathbb{F}^{-1}[\underline{u}] \cdot \underline{v} \mathrm{d} \Gamma_0
$$

## Instructions:

Each particular simulation is contained within the `main.py` file in each folder. Code in common is stores in the `.src/` folder.

Run the desired simulation directly from this directory.

```bash
./run_push_cornea.sh ${SIMULATION_TYPE} ${PLATFORM}
```

`SIMULATION_TYPE` can be one of the following:

- `svk_constant`
- `svk_linear`
- `svk_exopnential`
- `hgo_constant`
- `hgo_linear`
- `hgo_expoential`

`PLATFORM` can be one of the following:

- `local`: run the python `main.py` file like usual.
- `docker`: will run the simulation inside a docker container. See the Asimov documentation for more details.

Note that is `PLATFORM` is not specified, will default to the `local` option.

You can edit each `main.py` files to specify settings. See `src/user_inputs.py` for configuration options.

## Simulation types

See the documentation entries on both material laws in order to know the expression of their stress-strain potentials.

### SVK:

Cornea will follow the SVK model: will try to optimize for the $\mu$ parameter (will not try to optimize $\lambda$, because we are in a case of near-incompressibility: $\lambda \gg \mu$ and $\lambda \propto \mu$).

If one is running a simulation with a gradient, it will try to optimize for a $\mu_{\text{bot}}$ and a $\mu_{\text{top}}$ parameters: the values $\mu$ will take respectively on the top and bottom surface.

### HGO

Cornea will follow the SVK model: will try to optimize for the $k_1$ and $k_2$ parameters.

If one is running a simulation with a gradient, it will try to optimize for a $k_{1, \text{bot}}$ and a $k_{1, \text{top}}$ parameters: the values $k_1$ will take respectively on the top and bottom surface.


## Gradients

For each material law, you will have the option to set a parameter gradient instead of the parameter to be constant.

![gradient_cornea_diagram.svg](/_static/resources/gradient_cornea_diagram.svg)

One defines a gradient on the conrea mesh by setting the boundary counditions that it must be 0 on the bottom face (blue) and 1 on the top face (red). Then we use FEM to solve the following differential equation 

$$
\Delta g_{\text{linear}} = 0
$$

This differential equation becomes in weak form:

$$
\Pi = \int_\Omega \underline{\nabla g_{\text{linear}}} \cdot \underline{\nabla g_{\text{test}}} \mathrm{d} V_0
$$

## References

Please find bellow the reference for both images found in this folder.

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
