SPiBlender
==========

SPiBlender is a package devoted to the generation of synthetic images for spaceborn instruments
based on SPICE geometry. It integrates Blender for rendering engine. 

SPICE is an essential tool for scientists and engineers alike in the 
planetary science field for Solar System Geometry. Please visit the NAIF 
website for more details about SPICE.

![alt text](https://github.com/esaSPICEservice/spiblender/blob/main/SIM/JUICE_JMC-12034-12-24T21:17:14.png?raw=true) 

Function and Purpose
--------------------

The generation of synthetic images is used in different steps of a space mission, from AOCS and GNC systems,
to Instrument Calibration and Data Analysis. SPiBlender requires the user to specify 
few parameters regarding the observing camera and time of interest, and SPiBlender
obtains the rest of the required geometric parameters from the kernel pool of the specified meta-kernel
to be loaded. 

SPiBlender is developed and maintained by the [ESA SPICE Service (ESS)](https://spice.esac.esa.int).


Approach for SPiBlender
----------------------

SPiBlender can either be provided as a Service by ESS or it can be provided as a 
piece of software to be integrated in the given project SGS system. Configuration 
management and distribution of the software is discussed in the appropriate 
section of this document. Depending on the taken approach the relationships 
with other systems might change. What is described here assumes service providing 


Configuration file
------------------

The parameters to be specified in the configuration file are described hereafter:

- **Metakernel**: Path to the meta-kernel to load.
- **utc0**: Start date
- **utcf**: End date
- **tsamples**: Number of samples (number of images)
- **instrument**: Name of instrument as defined in the SPICE Instrument Kernel for which field of view and detector parameters will be extracted
- **lt**: Light-time correction method. 
- **yfov** (optional): Field of view reference angle, if left blank, SPiBlender will try to obtain the reference angle from the kernel pool 
- **pxlines** (optional): Pixel lines, if left blank, SPiBlender will try to obtain the pixel lines from the kernel pool 
- **pxsamples** (optional): Pixel samples, if left blank, SPiBlender will try to obtain the pixel samples from the kernel pool 
- **lightfactor**: Float controlling the intensity of the illumination source
- **output**: Path to the output directory where to save the render images

Insolation maps
---------------

``insolation.py`` colours a 3D model according to how much sunlight each of
its faces receives over a period of time, using the SPICE geometry of the
specified meta-kernel. For every face and time sample it computes

    flux = S0 / d_au^2 * max(0, n . s) * shadow * eclipse

where ``n`` is the face normal and ``s`` the direction to the Sun in the
model frame, ``shadow`` comes from ray casting against the model itself and
any ``occluders`` (other parts of the spacecraft that move with their own
frames, e.g. solar arrays or antennas), and ``eclipse`` is the visible
fraction of the solar disc behind ``eclipse_bodies``. The flux is integrated
in time (trapezoidal rule).

The model can be an OBJ/PLY file (``models/``) or a SPICE DSK (type 2 plate
model); for a DSK the frame and centre are taken from the file, so
``target`` and ``target_frame`` can be omitted.

    python insolation.py examples/juice_rwi_pc6.json
    blender -b -P insolation_blender.py -- SIM/insolation/juice_rpwi_rwi_pc6_insolation.ply
    python insolation_blender.py SIM/insolation/juice_rpwi_rwi_pc6_insolation.ply --zoom 7 --suffix _hub

Configuration parameters (``config_insolation.json``):

- **metakernel**: Path to the meta-kernel to load. **kernels** (optional): extra kernels.
- **model**: OBJ/PLY/GLB file or DSK file (``.bds``).
- **model_axes**: ``identity`` (default) or ``blender_y_up`` for an OBJ exported from Blender
  with the default Y-up convention, or a 3x3 model-to-frame matrix. Not used with DSKs.
- **target**, **target_frame**: SPICE body and frame of the model (taken from the DSK when omitted).
- **utc0**, **utcf**: Start and end of the period. **step**: sampling step [s] (or **tsamples**).
- **lt**: Aberration correction for the Sun position.
- **eclipse_bodies**: Bodies that can hide the Sun (e.g. ``["JUPITER", "GANYMEDE"]``).
- **self_shadowing**: Shadows cast by the model on itself (default ``true``).
- **two_sided**: Light faces on whichever side faces the Sun. Use it for models
  with inconsistent face winding (the script warns about it) and for thin sheets.
- **occluders**: List of ``{"model": ..., "frame": ..., "center": ...}`` objects that cast
  shadows on the model; frame and centre default to the DSK ones.
- **solar_constant**: Solar flux at 1 AU [W/m2] (default 1361).
- **quantity**: Value used for the colours: ``energy`` [MJ/m2], ``mean_flux`` [W/m2],
  ``max_flux`` [W/m2] or ``sunlit_fraction``.
- **colormap**, **vmin**, **vmax**, **log_scale**: Colour scale (matplotlib colour map).
- **output**: Output directory.
- **sun_angle_bins** (optional): Split the period by the angle between the Sun and an axis,
  e.g. ``{"axis": [-1, 0, 0], "frame": "JUICE_SPACECRAFT", "observer": "JUICE",
  "edges": [0, 10, 30, 40, 90], "quantity": "mean_flux"}``. One map is written per angle
  range (only the samples in that range are used), all with the same colour scale, plus
  ``*_sun_bins.json`` with the time spent in each range and its periods (UTC start/end of
  each continuous interval) and ``*_sun_angle.csv`` with the Sun angle at every sample.

Outputs: ``*_insolation.ply`` and ``*.glb`` (model with per-face colours),
``*.npz`` (all values per face and the Sun geometry per sample),
``*_summary.json``, ``*_colorbar.png`` and ``*_preview.png``. ``insolation_blender.py``
renders the coloured model with Cycles from the Sun, the opposite side and the side.

Additional requirements: [trimesh](https://trimsh.org/) with
[rtree](https://pypi.org/project/rtree/) and [embreex](https://github.com/trimesh/embreex)
(ray casting), matplotlib, spiceypy (``pip install trimesh rtree embreex matplotlib spiceypy``).
``insolation_blender.py`` also accepts ``--view-vector x,y,z`` to render several maps from
the same point of view.
Run the tests with ``python -m pytest tests``.


Installation
------------

There is no need to install SPiBlender. If you wish to use SPiBlender, first download or clone the project. 
Then update the config file ``config.json`` with the parameters for your study case and the shell script ``render.sh``
with the path to your Blender installation. This shell script illustrates how to execute the ``spiblender.py`` Python
script from the command line without Blender GUI. 


Requirements:
-------------

- [Blender](https://www.blender.org/) >= 3.2
- [Python](https://www.python.org/) >= 3.6
- [numpy](https://numpy.org/) >= 1.8.0
- [matplotlib](https://matplotlib.org/) >= 3.5.0
- [spiceypy](https://github.com/AndrewAnnex/SpiceyPy/) >= 4.0.3
- [trimesh](https://trimsh.org/) >= 3.14.1
- [pyrender](https://github.com/mmatl/pyrender/) >= 0.1.45


How to Help
-----------

Feedback and new functionalities are always welcome, if you discover that a 
function is not 
working as expected or if you have a function that you believe can be of 
interest to other people please open an issue or contact [me](alfredo.escalantd.lopez@ext.esa.int).


Known Working Environments:
---------------------------

SPiBlender is compatible with modern 64 bits versions of Linux and Mac. 
If you run into issues with your system please submit an issue with details. 

- OS: OS X, Linux
- CPU: 64bit
- Python 3.5