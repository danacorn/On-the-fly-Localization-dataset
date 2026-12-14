"""Build the pinned gpuRIR reference with a reproducible diffuse RNG."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


REVISION = 'fd8af43a4a113d3c2c05f0085a0119ecb1f1a484'


def replace(path, old, new):
    contents = path.read_text(encoding='utf-8')
    if contents.count(old) != 1:
        raise ValueError(f'Unexpected pinned gpuRIR source at {path}')
    path.write_text(contents.replace(old, new), encoding='utf-8')


def build(source, cuda, compute, destination):
    with tempfile.TemporaryDirectory(prefix='gpuRIR-build-') as temp:
        root = Path(temp)
        archive = root/'source.tar'
        subprocess.run(['git', '-C', str(source), 'archive', '-o', str(archive),
                        REVISION, 'src', 'gpuRIR'], check=True)
        subprocess.run(['tar', '-xf', str(archive), '-C', str(root)], check=True)
        src = root/'src'
        replace(src/'gpuRIR_cuda.h', 'gpuRIR_cuda(bool, bool);',
                'gpuRIR_cuda(bool, bool);\n  static void set_seed(unsigned long long seed);')
        replace(src/'python_bind.cpp', 'm.doc() =',
                'm.def("set_seed", &gpuRIR_cuda::set_seed);\n  m.doc() =')
        with (src/'gpuRIR_cuda.cu').open('a', encoding='utf-8') as stream:
            stream.write("""
void gpuRIR_cuda::set_seed(unsigned long long seed) {
    gpuErrchk(curandSetPseudoRandomGeneratorSeed(cuRandGenWrap.gen, seed));
    gpuErrchk(curandSetGeneratorOffset(cuRandGenWrap.gen, 0ULL));
}
""")
        flags = subprocess.check_output([sys.executable, '-m', 'pybind11', '--includes'], text=True).split()
        obj = root/'gpuRIR_cuda.o'
        subprocess.run([str(cuda/'bin/nvcc'), '-O3', '-Xcompiler', '-fPIC', '-D_FORCE_INLINES',
                        '-gencode', f'arch=compute_{compute},code=sm_{compute}', '-c',
                        str(src/'gpuRIR_cuda.cu'), '-o', str(obj)], check=True)
        target = root/f"gpuRIR_bind{sysconfig.get_config_var('EXT_SUFFIX')}"
        subprocess.run(['g++', '-DNDEBUG', '-O3', '-std=c++17', '-shared', '-fPIC', *flags,
                        f'-I{cuda / "include"}', str(src/'python_bind.cpp'), str(obj),
                        f'-L{cuda / "lib64"}', '-lcurand', '-lcufft', '-lcudart', '-o', str(target)], check=True)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root/'gpuRIR', destination/'gpuRIR')
        shutil.copy2(target, destination/target.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help=f'gpuRIR git checkout containing {REVISION}')
    parser.add_argument('destination', type=Path, help='A new or empty directory to add to PYTHONPATH')
    parser.add_argument('--cuda', type=Path, help='CUDA toolkit root (default: discovered by PyTorch)')
    parser.add_argument('--compute', type=int, help='CUDA compute capability times ten (default: current device)')
    args = parser.parse_args()
    if args.destination.exists() and (not args.destination.is_dir() or any(args.destination.iterdir())):
        parser.error('destination must be a new or empty directory')
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    if args.cuda is None and CUDA_HOME is None:
        parser.error('Supply --cuda with the CUDA toolkit directory')
    compute = args.compute
    if compute is None:
        if not torch.cuda.is_available():
            parser.error('Supply --compute when building without a visible CUDA GPU')
        major, minor = torch.cuda.get_device_capability()
        compute = 10 * major + minor
    build(args.source, args.cuda or Path(CUDA_HOME), compute, args.destination)


if __name__ == '__main__':
    main()
