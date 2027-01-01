#!/usr/bin/env python3
"""Build Cargo's selected package sources before dependencies reach crates.io.

This checks file inclusion, not registry publication. The isolated manifest
retains the root archmage dependency and uses the packaged `rav1d-asm` source
plus the local disjoint-mut source. Run cargo publish --dry-run separately
after dependencies are published.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--work-dir', type=Path, required=True)
p.add_argument('--target', help='Optional Rust cross-compilation target')
p.add_argument('--features', nargs='+', default=[
    'default',
    'untracked',
    'c-ffi',
    'asm',
    'partial_asm',
    'forbid-unsafe',
    'asm,forbid-unsafe',
    'partial_asm,forbid-unsafe',
])
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
w = a.work_dir.resolve()
w.mkdir(parents=True, exist_ok=False)


def stage_package(package: str, pkg_root: Path, dest: Path, list_name: str):
    dest.mkdir()
    listing = subprocess.run(['cargo', 'package', '-p', package, '--list', '--allow-dirty'],
                             cwd=root, capture_output=True, text=True, check=True)
    (w / list_name).write_text(listing.stdout)
    records = []
    for name in listing.stdout.splitlines():
        source = pkg_root / name
        if not source.is_file():
            continue  # Cargo-generated manifest/lock/VCS metadata.
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records.append({'path': name, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    return records


stage = w / 'source'
asm_stage = w / 'rav1d-asm'
records = stage_package('rav1d-safe', root, stage, 'package-list.txt')
asm_records = stage_package('rav1d-asm', root / 'crates/rav1d-asm', asm_stage, 'rav1d-asm-package-list.txt')

required_safe = ['docs/RUST_CODEC_WORKFLOW.md']
for name in required_safe:
    assert (stage / name).is_file(), 'Missing rav1d-safe package input: ' + name
# Verify default rav1d-safe package does NOT carry assembly sources.
assert not list(stage.rglob('*.asm')) and not list(stage.rglob('*.S')), \
    'rav1d-safe package should not bundle assembly sources'

required_asm = ['src/ext/x86/x86inc.asm', 'src/x86/msac.asm', 'src/arm/asm.S',
                'src/arm/asm-offsets.h', 'src/arm/32/msac.S', 'src/arm/64/msac.S']
for name in required_asm:
    assert (asm_stage / name).is_file(), 'Missing rav1d-asm package input: ' + name

manifest = (stage / 'Cargo.toml').read_text()
manifest = re.sub(r'members = \[[^\]]*\]', 'members = ["."]', manifest)
manifest = manifest.replace('path = "crates/rav1d-asm"',
                            'path = ' + json.dumps(str(asm_stage)))
manifest = manifest.replace('path = "crates/rav1d-disjoint-mut"',
                            'path = ' + json.dumps(str(root / 'crates/rav1d-disjoint-mut')))
# Cargo's normalized package manifest omits excluded benchmark targets too.
manifest = re.sub(r'\[\[bench\]\][\s\S]*?(?=\n\[|\Z)', '', manifest)
(stage / 'Cargo.toml').write_text(manifest)
env = os.environ.copy()
env.pop('CARGO_ENCODED_RUSTFLAGS', None)
env.pop('RUSTFLAGS', None)
env['CARGO_TARGET_DIR'] = str(w / 'target')
env['CARGO_TERM_COLOR'] = 'never'
results = []
for features in a.features:
    command = ['cargo', 'build', '--manifest-path', str(stage / 'Cargo.toml'), '--lib']
    if a.target:
        command += ['--target', a.target]
    if features != 'default':
        command += ['--features', features]
    start = time.monotonic()
    log = w / (features + '.log')
    with log.open('w') as output:
        result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
    results.append({'features': features, 'command': command, 'exit': result.returncode,
                    'seconds': round(time.monotonic() - start, 2),
                    'log_sha256': hashlib.sha256(log.read_bytes()).hexdigest()})
    (w / 'results.json').write_text(json.dumps({
        'source_files': records,
        'asm_source_files': asm_records,
        'builds': results,
    }, indent=2) + '\n')
    print(features, result.returncode, flush=True)
    if result.returncode:
        print(log.read_text()[-5000:])
        raise SystemExit(result.returncode)
