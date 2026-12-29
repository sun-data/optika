optika
======

:mod:`optika` is a Python package for designing optical systems inspired by
`Zemax <https://en.wikipedia.org/wiki/Zemax>`_.
It allows the user to compute the spectral response and resolution of an
arbitrary optical system and optimize it using :mod:`scipy.optimize`.
The main design goals of :mod:`optika` are to

* Use :mod:`astropy.units` to specify the parameters of an optical system.
* Automatically compute the field of view and entrance pupil of a given optical
  system.
* Allow for :math:`n`-dimensional configurations of an optical system by allowing
  its parameters to be array-like.
* Compute uncertainties in the performance of an optical system using
  the Monte-Carlo method.

To satisfy the last two design goals, :mod:`optika` uses the
purpose-built :mod:`named_arrays` package as a backend.
:mod:`named_arrays` is an implementation of a
`named tensor <https://nlp.seas.harvard.edu/NamedTensor>`_,
which allows the user to name the axes in an :math:`n`-dimensional array.
This makes specifying :math:`n`-dimensional configurations in :mod:`optika`
easier since the user doesn't have to manually insert singleton dimensions
to broadcast orthogonal configuration changes against each other.
Furthermore, :mod:`named_arrays` provides an implementation of a 3D vector,
:class:`~named_arrays.Cartesian3dVectorArray`, which is convenient to use since
many of the inputs and outputs of :mod:`optika` can be represented as 3D vectors.

Installation
------------

:mod:`optika` is published on PyPI and can be installed using::

    pip install optika


Features
--------

* Sequential raytrace modeling of an optical system
* Stratified random sampling of input rays for faster convergence
* Image simulation of a given scene using an optical system
* Huygens point-spread functions, from a raytrace and the Rayleigh-Sommerfeld
  diffraction integral, with their encircled energy, full width at half
  maximum, and MTF
* Fast linear forward model approximating a raytraced system, for imaging many
  scenes without raytracing each one
* Spherical, conical, and toroidal surface sag profiles
* Circular, rectangular, and polygonal apertures
* Baffles with openings cut to fit the beam of a system, and drawings of them
  to make them from
* Support for mirrors and arbitrary multilayer coatings
* Refractive materials with Sellmeier dispersion (e.g. N-BK7, F2) or
  tabulated optical constants (e.g. MgF2, CaF2)
* Mirrors and filters with measured reflectivity or transmissivity
* Diffraction grating support

  * Constant, polynomial and holographic ruling spacing
  * Sinusoidal, square, rectangular, sawtooth, and triangular ruling profiles

* CCD/CMOS sensor simulation

  * Quantum efficiency
  * Noise simulation
  * Charge diffusion

Limitations
-----------

* **Polarization**. Different polarization states are not propagated through the
  system.
* **Physical Optics**. Diffraction is only computed from the last surface to
  the sensor, by :meth:`~optika.systems.SequentialSystem.psf`.
  Apertures before the last surface vignette the rays, but do not diffract
  them.
* **Glass Catalog**. :mod:`optika` has a wide array of optical
  constants from sources such as :cite:t:`Palik1997` and :cite:t:`Henke1993`,
  and the :class:`~optika.materials.Glass` material provides Sellmeier dispersion
  for a few common glasses (e.g. N-BK7, F2), but it does not yet have a
  comprehensive glass database like Zemax does.

Differences from Zemax
----------------------

* The position and orientation of surfaces in :mod:`optika` are specified in
  global coordinates instead of coordinates relative to the last surface.

* The field of view is automatically calculated, there is no need to set the
  extent of the field.

* Diffraction grating rulings are now a parameter of an optical surface.
  There is no need to change the type of surface to allow for different ruling
  designs.


Examples
========

Compute the transmissivity of a thin filter, such as the aluminum filters used
to reject visible light on solar instruments.

.. jupyter-execute::

    import matplotlib.pyplot as plt
    import astropy.units as u
    import named_arrays as na
    import optika

    # Define the wavelengths at which to compute the transmissivity
    wavelength = na.geomspace(100, 800, axis="wavelength", num=201) * u.AA

    # Compute the efficiency of a 100 nm layer of aluminum
    reflectivity, transmissivity = optika.materials.multilayer_efficiency(
        wavelength=wavelength,
        layers=optika.materials.Layer(
            chemical="Al",
            thickness=1000 * u.AA,
        ),
    )

    # Plot the transmissivity, which drops sharply at the aluminum L edge
    fig, ax = plt.subplots(constrained_layout=True)
    na.plt.plot(wavelength, transmissivity.average, ax=ax, axis="wavelength");
    ax.set_xscale("log");
    ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
    ax.set_ylabel("transmissivity");

|

Compute the effective quantum efficiency of a back-illuminated CCD, and compare
it to the theoretical maximum for the same sensor.

.. jupyter-execute::

    # Define the wavelengths at which to compute the quantum efficiency
    wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

    # Compute the effective quantum efficiency of the sensor
    eqe = optika.sensors.quantum_efficiency_effective(
        wavelength=wavelength,
    )

    # Compute the quantum efficiency of an ideal back surface
    eqe_max = optika.sensors.quantum_efficiency_effective(
        wavelength=wavelength,
        cce_backsurface=1,
    )

    # Plot both
    fig, ax = plt.subplots(constrained_layout=True)
    na.plt.plot(wavelength, eqe, ax=ax, axis="wavelength", label="effective");
    na.plt.plot(wavelength, eqe_max, ax=ax, axis="wavelength", label="ideal back surface");
    ax.set_xscale("log");
    ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
    ax.set_ylabel("quantum efficiency");
    ax.legend();

|

For a complete optical system, including a raytrace and a simulated image, see
the worked Newtonian telescope in
:class:`optika.systems.SequentialSystem`.

|


Tutorials
=========

Jupyter notebook examples on how to use :mod:`optika`.

.. toctree::
    :maxdepth: 1

    tutorials/prime_focus


Topic Guides
============

Longer descriptions of how parts of :mod:`optika` work.

.. toctree::
    :maxdepth: 1

    stop_finding


Citation
========

If you use :mod:`optika` in your research, please cite it.
The citation metadata is kept in
`CITATION.cff <https://github.com/sun-data/optika/blob/main/CITATION.cff>`_,
which the "Cite this repository" button on the
`GitHub page <https://github.com/sun-data/optika>`_
can export as BibTeX or APA.

Every release of :mod:`optika` is archived on Zenodo with its own DOI.
The concept DOI,
`10.5281/zenodo.23074621 <https://doi.org/10.5281/zenodo.23074621>`_,
always resolves to the latest version,
and the Zenodo page lists the DOI of every version.
Please include the version of :mod:`optika` that you used,
which is given by ``importlib.metadata.version("optika")``.
The BibTeX entry below uses the concept DOI.
To cite a specific version instead,
replace ``doi`` with the DOI of that version.

.. code-block:: bibtex

    @software{optika,
      author = {Smart, Roy T. and Parker, Jacob D. and Kankelborg, Charles C.},
      title = {optika},
      version = {X.Y.Z},
      doi = {10.5281/zenodo.23074621},
      url = {https://github.com/sun-data/optika},
    }


API Reference
=============

An in-depth description of the interfaces in this package.

.. autosummary::
    :toctree: _autosummary
    :template: module_custom.rst
    :recursive:

    optika


References
==========

.. bibliography::

|


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
