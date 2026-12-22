Cooperative fusion memory probe

From a built CUDA checkout, run:

  PYTHONPATH=. compute-sanitizer --tool memcheck --report-api-errors explicit \
    --error-exitcode 1 python benchmarks/fusion_scheduling/memory_probe.py

The probe checks the count and iterative mask update on a multi-block launch.
