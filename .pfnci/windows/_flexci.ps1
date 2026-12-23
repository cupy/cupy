function ActivatePython($version) {
    # Bootstrap uv.
    $uv_root = Join-Path $Env:TEMP "cupy-ci-uv"
    if (-not (Test-Path "$uv_root\uv.exe")) {
        $Env:UV_UNMANAGED_INSTALL = $uv_root
        RunOrDie powershell -NoProfile -ExecutionPolicy Bypass -Command `
            "Invoke-RestMethod -ErrorAction Stop https://astral.sh/uv/install.ps1 | Invoke-Expression"
    }

    # Download the requested interpreter and seed pip for the existing install steps.
    $venv = Join-Path $Env:TEMP "cupy-ci-venv-$version"
    RunOrDie "$uv_root\uv.exe" venv --clear --seed --managed-python --python $version $venv
    $Env:VIRTUAL_ENV = $venv
    $Env:PATH = "$venv\Scripts;" + $Env:PATH
}

function ActivateCUDA($version) {
    if ($Env:CUPY_CI_CTK_FROM_PIP -eq "1") {
        # test.ps1 installs the CTK from wheels; hide the CTKs on the image.
        Remove-Item Env:CUDA_PATH -ErrorAction SilentlyContinue
        Remove-Item Env:CUDA_HOME -ErrorAction SilentlyContinue
        return
    }
    # The CTK installer sets CUDA_PATH_V<major>_<minor> per version, so a new
    # CTK on the image needs no change here. "<major>.x" is the newest minor.
    if ($version -match '^(\d+)\.x$') {
        $major = $Matches[1]
        $var = Get-ChildItem Env: |
            Where-Object { $_.Name -match "^CUDA_PATH_V${major}_\d+$" } |
            Sort-Object { [int]($_.Name -replace '^.*_', '') } |
            Select-Object -Last 1
    } else {
        $var = Get-Item ("Env:CUDA_PATH_V" + $version.Replace(".", "_")) -ErrorAction SilentlyContinue
    }
    if (-not $var -or -not $var.Value) {
        throw "CUDA $version is not installed on this image; set CUPY_CI_CTK_FROM_PIP=1 to install it from wheels"
    }
    $Env:CUDA_PATH = $var.Value
    $Env:PATH = "$Env:CUDA_PATH\bin;$Env:CUDA_PATH\bin\x64;" + $Env:PATH
}

function IsPullRequestTest() {
    return ${Env:FLEXCI_BRANCH} -ne $null -and ${Env:FLEXCI_BRANCH}.StartsWith("refs/pull/")
}

function GetPullRequestNumber() {
    if (${Env:FLEXCI_BRANCH} -match "refs/pull/(\d+)/") {
        return $matches[1]
    }
    return 0
}

function PrioritizeFlexCIDaemon() {
    echo "Prioritizing FlexCI daemon process..."
    wmic.exe process where 'name="imosci.exe"' CALL setpriority realtime
    if (-not $?) {
        throw "Failed to change priority of daemon (exit code = $LastExitCode)"
    }
}

function EnableLongPaths() {
    Set-ItemProperty "Registry::HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -value 1
}
