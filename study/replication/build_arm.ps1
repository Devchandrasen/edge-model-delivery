param([string]$Ndk=$env:ANDROID_NDK_HOME)
$ErrorActionPreference='Stop'
$bin=Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/bin'
$compiler=Join-Path $bin 'clang++.exe'
& $compiler --target=aarch64-linux-android26 -std=c++17 -O3 -static-libstdc++ native.cpp -o edgebench-arm64
if ($LASTEXITCODE -ne 0) {throw 'Android build failed'}
& (Join-Path $bin 'llvm-readelf.exe') -h edgebench-arm64
if ($LASTEXITCODE -ne 0) {throw 'ELF validation failed'}
