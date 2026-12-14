param([string]$Ndk=$env:ANDROID_NDK_HOME)
$ErrorActionPreference='Stop'
if (!$Ndk) { $Ndk=Join-Path $env:LOCALAPPDATA 'Android/Sdk/ndk/28.2.13676358' }
$bin=Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/bin'
$lib='vendor/zstd-1.5.7/lib'
$cc=Join-Path $bin 'clang.exe'
$cxx=Join-Path $bin 'clang++.exe'
$objects=@()
New-Item -ItemType Directory -Force -Path obj|Out-Null
foreach($src in (Get-ChildItem "$lib/decompress/*.c","$lib/common/*.c")){
    $obj='obj/'+$src.BaseName+'.o'
    if (!(Test-Path -LiteralPath $obj)) {
        & $cc --target=aarch64-linux-android26 -O3 -DZSTD_DISABLE_ASM -c $src.FullName -o $obj
        if ($LASTEXITCODE -ne 0) {throw $src.Name}
    }
    $objects+=$obj
}
if (Test-Path -LiteralPath 'phone.cpp'){
    & $cxx --target=aarch64-linux-android26 -std=c++17 -O3 -static-libstdc++ -Ivendor/headers "-I$lib" phone.cpp @objects -Lvendor/jni/arm64-v8a -lonnxruntime "-Wl,-z,max-page-size=16384" -o phonebench
    if ($LASTEXITCODE -ne 0){throw 'compile failed'}
    & (Join-Path $bin 'llvm-readelf.exe') -d phonebench | Select-String 'NEEDED'
}
