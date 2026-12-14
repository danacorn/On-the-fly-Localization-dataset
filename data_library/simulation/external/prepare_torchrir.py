"""Apply the integer sample-endpoint fix to a private torchRIR 3.0.1 install."""
import argparse
from importlib.metadata import distributions
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path, help='Directory passed to pip install --target')
    site = parser.parse_args().site
    versions = {pkg.version for pkg in distributions(path=[str(site)]) if pkg.name.lower() == 'torchrir'}
    if versions != {'3.0.1'}:
        parser.error('Expected torchRIR 3.0.1 in the supplied site directory')
    path = site/'torchrir/sim/ism/diffuse.py'
    source = path.read_text(encoding='utf-8')
    original = '    limit_seconds = maximum / fs\n'
    fixed = original + '    if seconds == limit_seconds:\n        return maximum\n'
    if original + '    if seconds == limit_seconds:\n' in source:
        return
    if source.count(original) != 1:
        raise ValueError(f'Unexpected torchRIR source at {path}')
    path.write_text(source.replace(original, fixed), encoding='utf-8')


if __name__ == '__main__':
    main()
