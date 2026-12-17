Param(
    [String]$cuda,
    [String]$python,
    [String]$numpy,
    [String]$scipy,
    [String]$test
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\_error_handler.ps1"

. "$PSScriptRoot\_flexci.ps1"


function DownloadCache([String]$gcs_dir, [String]$cupy_kernel_cache_file) {
    pushd $Env:USERPROFILE
    echo "Downloading kernel cache..."
    gsutil -m -q cp "$gcs_dir/$cupy_kernel_cache_file" .
    if (-not $?) {
        echo "*** Kernel cache unavailable ($gcs_dir/$cupy_kernel_cache_file)"
    } else {
        echo "Extracting kernel cache..."
        RunOrDie 7z x -aoa $cupy_kernel_cache_file
        rm $cupy_kernel_cache_file
    }
    popd
}

function UploadCache([String]$gcs_dir, [String]$cupy_kernel_cache_file) {
    # Limit *.cubin cache by total size.
    # Note: --expiry cannot be used as access time is not updated on Windows.
    # TODO: Also clean up ~/.cupy/callback_cache/*.ltoir
    echo "Trimming kernel cache..."
    RunOrDie python .pfnci\trim_cupy_kernel_cache.py --max-size 10737418240 --rm

    pushd $Env:USERPROFILE
    # -mx=0 ... no compression
    # -mtc=on ... preserve timestamp
    echo "Compressing kernel cache..."
    RunOrDie 7z a -tzip -mx=0 -mtc=on $cupy_kernel_cache_file .cupy
    echo "Uploading kernel cache..."
    RunOrDie gsutil -m -q cp $cupy_kernel_cache_file $gcs_dir/
    popd
}

function PublishTestResults {
    # Upload test results
    echo "Uploading test results..."
    $artifact_id = $Env:CI_JOB_ID
    RunOrDie gsutil -m -q cp cupy_build_log.txt cupy_test_log.txt "gs://chainer-artifacts-pfn-public-ci/cupy-ci/$artifact_id/"
    echo "Build Log:"
    echo "https://storage.googleapis.com/chainer-artifacts-pfn-public-ci/cupy-ci/$artifact_id/cupy_build_log.txt"
    echo "Test Log:"
    echo "https://storage.googleapis.com/chainer-artifacts-pfn-public-ci/cupy-ci/$artifact_id/cupy_test_log.txt"
}

function Main {
    PrioritizeFlexCIDaemon
    EnableLongPaths

    # Enable symbolic links and re-checkout
    git config core.symlinks true
    git reset --hard

    # Setup environment
    echo "Using CUDA $cuda and Python $python"
    ActivateCUDA $cuda
    ActivatePython $python

    RunOrDie nvidia-smi

    echo "Environment:"
    # Redact the wheel-fetch token (provisioned in the FlexCI job env) from the log.
    cmd.exe /C set | Where-Object { $_ -notmatch '^(CUPY_CI_GITHUB_TOKEN|GH_TOKEN)=' }

    # Build
    echo "Setting up test environment"
    RunOrDie python -V
    $gil_disabled = (& python -c "import sysconfig; print('1' if sysconfig.get_config_var('Py_GIL_DISABLED') else '0')").Trim() -eq '1'
    if ($python.EndsWith("t") -xor $gil_disabled) {
        throw "Python interpreter GIL mismatch: requested $python, Py_GIL_DISABLED=$gil_disabled"
    }
    # Bootstrap pip from a hash-pinned URL first: older pip releases still
    # trust the compromised eMudhra/emSign CAs and cannot upgrade themselves
    # safely. Keep the URL in sync with docker/python3/Dockerfile,
    # docker/rocm/Dockerfile and .github/workflows/scripts/pretest-rocm-test.sh.
    # Remove the pinned pip once the uv-seeded pip is >= 26.2.2 or the
    # uv-managed Python's ssl module blocks the eMudhra CAs.
    RunOrDie python -m pip install --disable-pip-version-check "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
    RunOrDie python -m pip install --disable-pip-version-check -U pip setuptools wheel
    RunOrDie python -m pip install -U google-cloud-storage  # For GCP kernel cache backend
    RunOrDie python -m pip freeze

    echo "Building..."
    $build_retval = 0
    RunOrDie python -m pip install "numpy==$numpy.*" "scipy==$scipy.*" "Cython==3.2.*,!=3.2.6"
    # TODO(seberg): Install cuda-cccl on Python 3.15 once releases are available.
    if ($python.StartsWith("3.15")) {
        echo "Skipping cuda-cccl: no Python 3.15 release available"
    # TODO(leofang): remove this win.cuda124 carve-out once NVIDIA/cccl#11885
    # is fixed and a cuda-cccl release NVVM-links cleanly against CTK 12.4.
    } elseif ($cuda -eq "12.4") {
        # cccl 1.2.1's bitcode trips a duplicate __half(__nv_bfloat16)
        # symbol when NVVM-linked against CTK 12.4. Skip the install so
        # cuda.compute is unavailable on this lane, matching linux.cuda124
        # (which pip-uninstalls cccl in its Dockerfile).
    } elseif ($cuda.StartsWith("12.")) {
        RunOrDie python -m pip install "cuda-cccl[minimal-sysctk12]>=1.1.1,!=1.2.0"
    } else {
        RunOrDie python -m pip install "cuda-cccl[minimal-sysctk13]>=1.1.1,!=1.2.0"
    }

    # Fetch the CuPy wheel built by GHA (.github/workflows/ci.yml -> build-wheel.yml)
    # for the commit under test, then pip-install it. Artifacts are
    # producer-pinned: only artifacts uploaded by a successful pull_request or
    # push run of ci.yml at the exact commit under test are accepted. Failures
    # at this step mean either the wheel-build matrix does not cover this
    # (CUDA, Python) tuple (by design, until it is expanded), or a fresh /test
    # needs to be issued.
    if (-not $Env:CUPY_CI_GITHUB_TOKEN) {
        throw "CUPY_CI_GITHUB_TOKEN env var is required to fetch wheel artifacts from cupy/cupy CI"
    }
    $Env:GH_TOKEN = $Env:CUPY_CI_GITHUB_TOKEN

    # The FlexCI Windows image has no gh CLI (only the Linux Dockerfiles install
    # it); fetch the pinned build and prepend it to PATH. Keep the version in
    # sync with GH_CLI_VERSION in .pfnci/generate.py.
    $gh_version = "2.95.0"
    $gh_root = Join-Path $Env:TEMP "gh-$gh_version"
    if (-not (Test-Path $gh_root)) {
        $gh_zip = "$gh_root.zip"
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/cli/cli/releases/download/v$gh_version/gh_${gh_version}_windows_amd64.zip" -OutFile $gh_zip
        Expand-Archive -Path $gh_zip -DestinationPath $gh_root -Force
    }
    $gh_exe = (Get-ChildItem -Path $gh_root -Recurse -Filter gh.exe | Select-Object -First 1).FullName
    if (-not $gh_exe) { throw "gh.exe not found after extracting gh $gh_version" }
    $Env:PATH = "$(Split-Path $gh_exe);$Env:PATH"
    RunOrDie gh --version

    $py_ver = (& python -c "import sys, sysconfig; print(f'{sys.version_info.major}.{sys.version_info.minor}' + ('t' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''))").Trim()
    $cuda_major = $cuda.Split(".")[0]

    # Derive the artifact suffix ci-guard.sh emits:
    #   PR (pull_request labeled):  pr<N>-<head sha>
    #   push (post-merge):          <sha>
    # FLEXCI_BRANCH is refs/pull/<N>/head on PR tests, else a branch ref.
    if (IsPullRequestTest) {
        $pr_number = (GetPullRequestNumber)
        $suffix_prefix = "pr${pr_number}-"
        $event = "pull_request"
    } else {
        $suffix_prefix = ""
        $event = "push"
    }

    # The tested commit comes from FlexCI's job environment, not from the
    # checkout's git history: FLEXCI_REFERENCE_COMMIT_ID is set on PR builds
    # (refs/pull/N/merge) and FLEXCI_COMMIT_ID on push builds. This gives one
    # unambiguous SHA instead of a HEAD/HEAD^2 guess. (The Windows checkout
    # still keeps .git -- see the symlink re-checkout above -- so config.pbtxt
    # keeps include_dot_git for these targets.)
    $tested_sha = if ($Env:FLEXCI_REFERENCE_COMMIT_ID) { $Env:FLEXCI_REFERENCE_COMMIT_ID } else { $Env:FLEXCI_COMMIT_ID }
    if (-not $tested_sha) { throw "Neither FLEXCI_REFERENCE_COMMIT_ID nor FLEXCI_COMMIT_ID is set (expected from the FlexCI job environment)" }
    $candidate_shas = @($tested_sha.Trim())

    $artifact_id = $null
    $run_id = $null
    foreach ($sha in $candidate_shas) {
        $expected_name = "cupy-cuda${cuda_major}x-py${py_ver}-win-64-${suffix_prefix}${sha}"

        # The artifact name is unique per (PR, commit, platform, Python), so
        # query it directly -- each match carries its producing run id, which is
        # our Run ID (no run enumeration). gh failure is fatal. Emit @tsv, not a
        # "\(...)" jq format string: its embedded double-quotes get mangled by
        # PowerShell when building gh.exe's command line (gh then sees stray args).
        $rows = (& gh api --paginate "repos/cupy/cupy/actions/artifacts?name=${expected_name}&per_page=100" --jq '.artifacts[] | select(.expired == false) | [.workflow_run.head_sha, .id, .workflow_run.id] | @tsv')
        if ($LASTEXITCODE -ne 0) { throw "Failed to query wheel artifacts for ${sha}" }
        foreach ($row in $rows) {
            $parts = "$row".Trim() -split '\s+'
            if ($parts[0] -ne $sha) { continue }
            $cand_artifact = $parts[1]
            $cand_run = $parts[2]
            # Producer pin: confirm the producing run is a successful ci.yml run
            # for the expected event (the name is a free string any run could
            # pick); this also resolves the Run ID with no guessing.
            $meta = (& gh api "repos/cupy/cupy/actions/runs/${cand_run}" --jq '[.path, .event, .conclusion] | @tsv')
            if ($LASTEXITCODE -ne 0) { throw "Failed to query producing run ${cand_run}" }
            $m = "$meta".Trim() -split '\s+'
            if ($m[0] -eq ".github/workflows/ci.yml" -and $m[1] -eq $event -and $m[2] -eq "success") {
                $artifact_id = $cand_artifact
                $run_id = $cand_run
                break
            }
        }
        if ($artifact_id) { break }
    }
    if (-not $artifact_id) {
        throw "No wheel artifact from a successful ci.yml run for candidate SHAs: $($candidate_shas -join ', ') (name: cupy-cuda${cuda_major}x-py${py_ver}-win-64-${suffix_prefix}<sha>). Re-issue /test on the PR."
    }
    Write-Output "Resolved wheel $expected_name from ci.yml run $run_id"

    $wheel_dir = New-Item -ItemType Directory -Path ([System.IO.Path]::GetTempFileName() + ".d") -Force
    $dl_dir = $wheel_dir.FullName
    # Download (and extract) the wheel artifact by name from its producing run.
    # The name is unique within the run (build-wheel.yml uploads with
    # overwrite: true), and $run_id is the run the producer-pin above verified.
    RunOrDie gh run download $run_id --repo cupy/cupy --name $expected_name --dir $dl_dir
    # Drop the token from the environment before any PR-controlled code (pip
    # install / pytest) runs, so the test process cannot read it back.
    Remove-Item Env:GH_TOKEN -ErrorAction SilentlyContinue
    Remove-Item Env:CUPY_CI_GITHUB_TOKEN -ErrorAction SilentlyContinue

    $wheel = (Get-ChildItem -Path $wheel_dir.FullName -Filter '*.whl' | Select-Object -First 1).FullName
    if (-not $wheel) { throw "No wheel found under $($wheel_dir.FullName)" }

    # Targets whose CTK is not on the image (CUPY_CI_CTK_FROM_PIP) take it from
    # the cuda-toolkit wheels: CuPy's [ctk] extra, plus nvcc for the tests.
    $extras = "all,test"
    $ctk_wheels = @()
    if ($Env:CUPY_CI_CTK_FROM_PIP -eq "1") {
        $extras += ",ctk"
        $ctk_wheels += "cuda-toolkit[nvcc]==$cuda.*"
    }
    python -m pip install -v "${wheel}[${extras}]" @ctk_wheels > cupy_build_log.txt
    if (-not $?) {
        $build_retval = $LastExitCode
    }

    echo "------------------------------------------------------------------------------------------"
    echo "Last 10 lines from the build output:"
    Get-Content cupy_build_log.txt -Tail 10
    echo "------------------------------------------------------------------------------------------"

    if ($build_retval -ne 0) {
        echo "n/a" > cupy_test_log.txt
        PublishTestResults
        throw "Build failed with status $build_retval"
    }

    $Env:CUPY_TEST_GPU_LIMIT = $Env:GPU
    $Env:CUPY_ACCELERATORS = "cuda_compute,cub,nvmath"
    $Env:CUPY_DUMP_CUDA_SOURCE_ON_ERROR = "1"
    $Env:CUPY_NVRTC_USE_PCH = "1"

    # Unit test
    if ($test -eq "build") {
        return
    } elseif ($test -eq "test") {
        $pytest_opts = "-m", '"not slow and not multi_gpu"'
    } elseif ($test -eq "multi") {
        $pytest_opts = "-m", '"not slow and multi_gpu"'
    } elseif ($test -eq "slow") {
        $pytest_opts = "-m", "slow"
    } else {
        throw "Unsupported test target: $test"
    }

    RunOrDie python -m pip install pytest-run-parallel

    if ($python.EndsWith("t")) {
        # Limit OpenBLAS threads when running free-threaded tests in parallel.
        # To avoid apparent threading issue in sparse eighs tests.
        $Env:OMP_NUM_THREADS = "1"
        $Env:CUPY_TEST_RANDOM_SUBSAMPLE = "1"
        $pytest_opts += "--parallel-threads", "2"
    }

    # The fetched wheel can be built with a different CUDA minor than this
    # target's CUDA_PATH (cuda120/cuda130 install a cuda12x/13x wheel built with
    # 12.9/13.2), so test_CUDA_cuda's build-vs-runtime CUDA check fails. Mirror
    # the Linux wheel path (generate.py sets CUPY_CI_PYTEST_EXTRA_OPTS).
    # TODO (leofang): hard-coding CI deselection is not sustainable.
    $pytest_opts += "--deselect", "tests/install_tests/test_cupy_builder/test_features.py::test_CUDA_cuda"

    $base_branch = (Get-Content .pfnci\BRANCH)
    $is_pull_request = IsPullRequestTest
    $cache_archive = "windows-cuda${cuda}-${base_branch}.zip"
    $cache_gcs_dir = "gs://tmp-asia-pfn-public-ci/cupy-ci/cache"
    $cache_pr_gcs_dir = "${cache_gcs_dir}-pr-" + (GetPullRequestNumber)

    #DownloadCache "${cache_gcs_dir}" "${cache_archive}"
    #if ($is_pull_request) {
    #    DownloadCache "${cache_pr_gcs_dir}" "${cache_archive}"
    #}

    $Env:CUPY_CI_ENABLE_GCP_KERNEL_CACHE = "1"

    if (-Not $is_pull_request) {
        $Env:CUPY_TEST_FULL_COMBINATION = "1"
    }
    # Skip full test for these CUDA versions as compilation seems so slow
    if (($cuda -eq "12.0") -or ($cuda -eq "12.1") -or ($cuda -eq "12.2")) {
        $Env:CUPY_TEST_FULL_COMBINATION = "0"
    }

    pushd tests
    echo "CuPy Configuration:"
    RunOrDie python -c "import cupy; print(cupy); cupy.show_config()"
    echo "Running test..."
    # TODO(leofang): allow larger/adjustable timeout?
    $test_retval = RunWithTimeout -timeout 18000 -output ../cupy_test_log.txt -- python -m pytest -rfEX @pytest_opts .
    popd

    #if ($is_pull_request) {
    #    UploadCache "${cache_pr_gcs_dir}" "${cache_archive}"
    #} else {
    #    UploadCache "${cache_gcs_dir}" "${cache_archive}"
    #}

    echo "------------------------------------------------------------------------------------------"
    echo "Last 10 lines from the test output:"
    Get-Content cupy_test_log.txt -Tail 10
    echo "------------------------------------------------------------------------------------------"

    PublishTestResults
    if ($test_retval -ne 0) {
        throw "Test failed with status $test_retval"
    }
}

Main
