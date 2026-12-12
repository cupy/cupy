.. module:: cupy.fft

Discrete Fourier Transform (:mod:`cupy.fft`)
============================================

.. Hint:: `NumPy API Reference: Discrete Fourier Transform (numpy.fft) <https://numpy.org/doc/stable/reference/routines.fft.html>`_

.. seealso:: :doc:`scipy_fft`, :doc:`../user_guide/fft`

Standard FFTs
-------------

.. autosummary::
   :toctree: generated/

   fft
   ifft
   fft2
   ifft2
   fftn
   ifftn


Real FFTs
---------

.. autosummary::
   :toctree: generated/

   rfft
   irfft
   rfft2
   irfft2
   rfftn
   irfftn


Hermitian FFTs
--------------

.. autosummary::
   :toctree: generated/

   hfft
   ihfft


Helper routines
---------------

.. autosummary::
   :toctree: generated/

   fftfreq
   rfftfreq
   fftshift
   ifftshift

CuPy-specific APIs
------------------

CuPy has some additional configuration options available:

.. toctree::
   :maxdepth: 2

   fft.config


Normalization
-------------
The default normalization (``norm`` is ``"backward"`` or ``None``) has the direct transforms unscaled and the inverse transforms scaled by :math:`1/n`.
If the keyword argument ``norm`` is ``"forward"``, it is the exact opposite of ``"backward"``:
the direct transforms are scaled by :math:`1/n` and the inverse transforms are unscaled.
Finally, if the keyword argument ``norm`` is ``"ortho"``, both transforms are scaled by :math:`1/\sqrt{n}`.

Code compatibility features
---------------------------
FFT functions of NumPy always return numpy.ndarray which type is ``numpy.complex128`` or ``numpy.float64``.
CuPy functions do not follow the behavior, they will return ``numpy.complex64`` or ``numpy.float32`` if the type of the input is ``numpy.float16``, ``numpy.float32``, or ``numpy.complex64``.

Internally, ``cupy.fft`` creates an FFT plan for each transform. With the ``nvmath`` backend (on by default on CUDA-Python builds, see :envvar:`CUPY_ACCELERATORS`), supported transforms use `nvmath-python <https://docs.nvidia.com/cuda/nvmath-python/>`_ plans and the rest use *cuFFT plans* (see the `cuFFT documentation`_ for detail). For cuFFT plans, an n-dimensional plan will be used when possible, as opposed to applying separate 1D plans for each axis to be transformed. Using n-dimensional planning can provide better performance for multidimensional transforms, but requires more GPU memory than separable 1D planning.

Moreover, the automatic plan generation can be suppressed by using an existing plan returned by :func:`cupyx.scipy.fftpack.get_fft_plan` as a context manager, which also skips the ``nvmath`` backend. This is again a deviation from NumPy.

Finally, when using the high-level NumPy-like FFT APIs as listed above, internally the plans are cached for possible reuse. The plan cache can be retrieved by :func:`~cupy.fft::config.get_plan_cache`, and its current status can be queried by :func:`~cupy.fft.config.show_plan_cache_info`. For finer control of the plan cache, see :class:`~cupy.fft._cache.PlanCache`.


Multi-GPU FFT
-------------
:mod:`cupy.fft` can use multiple GPUs. To enable (disable) this feature, set :data:`cupy.fft::config.use_multi_gpus` to ``True`` (``False``). Next, to set the number of GPUs or the participating GPU IDs, use the function :func:`config.set_cufft_gpus`. All of the limitations listed in the `cuFFT documentation`_ apply here. In particular, using more than one GPU does not guarantee better performance.

.. deprecated:: 14.3

    Multi-GPU FFT support is deprecated.
    Use :class:`nvmath.distributed.fft.FFT` instead.


.. _cuFFT documentation: https://docs.nvidia.com/cuda/cufft/index.html
