"""Compile/link controls only; never call a device API."""
import pathlib
import subprocess
import sys
import tempfile

compiler, include, build = sys.argv[1:]
source = pathlib.Path(__file__).resolve().parent

def run(argv, success=True):
    result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('ARGV', argv, 'EXIT', result.returncode)
    print(result.stdout)
    assert (result.returncode == 0) == success
    return result.stdout

with tempfile.TemporaryDirectory(prefix='shim-control-', dir=build) as directory:
    root = pathlib.Path(directory)
    obj = str(root/'shim.o')
    common = [compiler, '-std=c++17', '-I'+include, '-c', str(source/'pflash_pool_shim.cpp'), '-o', obj]
    run(common + ['-DLUCE_VULKAN_ISOLATED=1'])
    symbols = run(['nm', '-g', '--defined-only', obj])
    assert 'luce_vulkan_unavailable_drafter_trim_pool' in symbols
    assert 'ggml_backend_cuda_trim_pool' not in symbols
    # Different return values prove the real CUDA ABI name cannot resolve to
    # our no-op even if both objects accidentally reach a downstream link.
    probe = root/'probe.cpp'
    probe.write_text('#include <cstddef>\n'
        'extern "C" size_t luce_vulkan_unavailable_drafter_trim_pool(void *);\n'
        'extern "C" size_t ggml_backend_cuda_trim_pool(void *) { return 37; }\n'
        'int main() { return ggml_backend_cuda_trim_pool(nullptr) == 37 && '
        'luce_vulkan_unavailable_drafter_trim_pool(nullptr) == 0 ? 0 : 1; }\n')
    exe = str(root/'probe')
    run([compiler, str(probe), obj, '-o', exe]); run([exe])
    for macros in [[], ['-DLUCE_VULKAN_ISOLATED=1', '-DGGML_USE_CUDA'],
                   ['-DLUCE_VULKAN_ISOLATED=1', '-DGGML_USE_HIP'],
                   ['-DLUCE_VULKAN_ISOLATED=1', '-D__CUDACC__'],
                   ['-DLUCE_VULKAN_ISOLATED=1', '-D__HIPCC__']]:
        text = run(common + macros, success=False)
        assert 'Vulkan PFlash shim requires an isolated non-CUDA/HIP target' in text
print('PASS shim is compile-guarded, symbol-isolated, and cannot replace a CUDA/HIP trim')
