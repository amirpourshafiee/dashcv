#!/bin/bash
# build.sh native|android|cross WORK     Fetches OpenCV and ONNX Runtime into WORK, checks them, and builds WORK/TARGET/devicetest.
# native: this Linux machine. cross: 64-bit ARM Linux from another machine. android: needs ANDROID_NDK_ROOT.
set -euo pipefail
target=$1; here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$2"; work=$(cd "$2" && pwd); ort=1.32.0; cv=4.12.0
get() { [ -f "$work/$1" ] || curl -sSfL -o "$work/$1" "$2"; echo "$3  $work/$1" | sha256sum -c --quiet; }
get opencv.tgz https://github.com/opencv/opencv/archive/refs/tags/$cv.tar.gz 44c106d5bb47efec04e531fd93008b3fcd1d27138985c5baf4eafac0e1ec9e9d
[ -d "$work/opencv-$cv" ] || tar xzf "$work/opencv.tgz" -C "$work"
extra=()
case $target in
  android)
    get ort.aar https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ort/onnxruntime-android-$ort.aar 8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628
    rt=$work/ort-android; mkdir -p "$rt/lib"; unzip -qo "$work/ort.aar" 'headers/*' jni/arm64-v8a/libonnxruntime.so -d "$rt"; mv -f "$rt/jni/arm64-v8a/libonnxruntime.so" "$rt/lib/"; rm -rf "$rt/include"; mv "$rt/headers" "$rt/include"
    extra=(-DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static) ;;
  native|cross)
    if [ "$target" = cross ] || [ "$(uname -m)" = aarch64 ]; then a=aarch64; sum=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939; else a=x64; sum=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503; fi
    get ort-$a.tgz https://github.com/microsoft/onnxruntime/releases/download/v$ort/onnxruntime-linux-$a-$ort.tgz $sum
    tar xzf "$work/ort-$a.tgz" -C "$work"; rt=$work/onnxruntime-linux-$a-$ort
    if [ "$target" = cross ]; then extra=(-DCMAKE_TOOLCHAIN_FILE="$here/../../cmake/embedded-arm64.cmake"); fi ;;
  *) echo "native, cross or android"; exit 2 ;;
esac
# Only what SIFT and ORB need. OpenCV picks faster code for newer processors by itself.
[ -f "$work/cv-$target/done" ] || { cmake -S "$work/opencv-$cv" -B "$work/cv-$target" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,features2d,flann -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF \
    -DBUILD_ANDROID_PROJECTS=OFF -DBUILD_ANDROID_EXAMPLES=OFF -DBUILD_JAVA=OFF -DWITH_OPENCL=OFF -DWITH_PROTOBUF=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF -DWITH_ADE=OFF -DWITH_TIFF=OFF -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_WEBP=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DWITH_AVIF=OFF -DWITH_FFMPEG=OFF -DWITH_GTK=OFF -DBUILD_ZLIB=ON \
    -DCMAKE_INSTALL_PREFIX="$work/cv-$target/out" "${extra[@]}" > "$work/cv-$target.log"; cmake --build "$work/cv-$target" --target install >> "$work/cv-$target.log"; touch "$work/cv-$target/done"; }
config=$(dirname "$(find "$work/cv-$target/out" -name OpenCVConfig.cmake | sort -r | tail -1)")
cmake -S "$here" -B "$work/$target" -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="$config" -DORT="$rt" "${extra[@]}" -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH > /dev/null
cmake --build "$work/$target"
cp -L "$rt/lib/libonnxruntime.so" "$work/$target/"; [ "$target" = android ] || mv "$work/$target/libonnxruntime.so" "$work/$target/libonnxruntime.so.1"
