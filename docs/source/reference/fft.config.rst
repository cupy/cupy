``cupy.fft.config``
===================

The ``cupy.fft.config`` object provides configuration options for FFTs and
FFT plans.

.. autoclass:: cupy.fft::config.set_cufft_callbacks
   :members:
   :special-members: __enter__, __exit__
.. autofunction:: cupy.fft::config.set_cufft_gpus
.. autofunction:: cupy.fft::config.get_plan_cache
.. autofunction:: cupy.fft::config.show_plan_cache_info
.. py:data:: cupy.fft.config.use_nvmath
   :type: bool
   :value: True

   Whether ``cupy.fft`` may execute transforms with nvmath-python.

   Defaults to ``True``. When ``True``, supported transforms use nvmath-python
   and unsupported cases fall back to CuPy's native cuFFT path. When ``False``,
   all transforms take CuPy's native cuFFT path. Has no effect on
   non-CUDA-Python builds (including ROCm) where nvmath-python is not used.

