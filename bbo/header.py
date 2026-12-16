import hashlib
import importlib.util
import os
import subprocess
import sys
import warnings
from importlib import metadata

from bbo import path_management


# Header of a file that is made from other files: "# key: value" comment lines at its beginning.
#   dep-file_NAME: file that the result depends on. Encoded with path_management, or "./name" for a file in the same
#     folder as the file that carries the header (since 0.2), so that results that refer to each other can be moved
#     together.
#   dep-hash_NAME / dep-size_NAME / dep-mtime_NAME: sha256 / bytes / modification time of that file.
# 0.2: relative dependencies ("./name").
header_version = "0.2"

# Entries that tell which program wrote a file, see generator_info()
GENERATOR = "generator"
GENERATOR_VERSION = "generator_version"
GENERATOR_COMMIT = "generator_commit"
MODIFIED = "+modified"


def check_header(file, recursive=None, search_next_to_file=True, missing='raise'):
    return check_dep_header(file, recursive, search_next_to_file, missing)


def find_dependency(file, dep_file, dep_hash=None, search_next_to_file=True):
    """Where a dependency of `file` is on this computer. dep_file: its dep-file entry. Returns None if it is not found.

    Entries of the form "./name" refer to the folder of `file`. A dependency that is not at its recorded place is
    also looked for next to `file`, under the same name (search_next_to_file): files are often moved or copied
    together. Such a file is only accepted if it has the recorded sha256 hash, so it needs dep_hash.
    """
    folder = os.path.dirname(os.path.abspath(file))
    path = str(path_management.decode_path(dep_file, relative_to=folder))
    if os.path.isfile(path):
        return path
    if path_management.is_relative(dep_file) and os.path.isfile(dep_file):
        return str(dep_file)  # headers written without path management: relative to the working directory
    if search_next_to_file and dep_hash is not None:
        candidate = os.path.join(folder, os.path.basename(path.replace("\\", "/")))
        if os.path.isfile(candidate) and calculate_sha256(candidate) == dep_hash:
            return candidate
    return None


def check_dep_header(file, recursive=None, search_next_to_file=True, missing='raise'):
    """Checks that the files that `file` was made from are still the same (hash, size or modification time, whatever
    its header records). Returns True, or raises:

        MissingDependencyError: a dependency is not found. Nothing is known about it.
        DependencyError: a dependency has changed (MissingDependencyError is a DependencyError, too).
        NoDependencyHeaderError: the file has no header.

    recursive: also check the dependencies of the dependencies (True, or the number of levels).
    search_next_to_file: see find_dependency.
    missing: 'raise', or 'warn': dependencies that are not found only give a MissingDependencyWarning each, e.g. if
        large files are not kept with the results. All others are still checked, and one that has changed is an error.
    """
    if missing not in ('raise', 'warn'):
        raise ValueError(f"missing has to be 'raise' or 'warn', not {missing!r}")
    # Recursive may be bool or an integer to
    if recursive is None:
        recursive = False

    with open(file, 'rb') as f:
        if f.read(1) != b'#':
            raise NoDependencyHeaderError(f"{file} does not have a dependency header", file)

    dep_headers = {}
    header_dict = read_header(file)
    for key, value in header_dict.items():
        if key.startswith('dep-') and '_' in key:
            (key_type, key) = key[4:].split('_', 1)
        else:
            continue
        if key not in dep_headers:
            dep_headers[key] = {}
        dep_headers[key][key_type] = value

    for key in dep_headers:
        if "file" not in dep_headers[key]:
            raise DependencyError(f"Dependency {key}: header has no dep-file_{key} entry", file)
        dep_file = find_dependency(file, dep_headers[key]["file"], dep_headers[key].get("hash"), search_next_to_file)
        if dep_file is None:
            text = f"Dependency {key}: {dep_headers[key]['file']} does not exist"
            if missing == 'raise':
                raise MissingDependencyError(text, file)
            warnings.warn(f"{file}: {text}", MissingDependencyWarning, stacklevel=2)
            continue

        if 'size' in dep_headers[key]:
            dep_size = dep_headers[key]['size']
            if not str(os.path.getsize(dep_file)) == dep_size:
                raise DependencyError(f"Dependency {key}: {dep_file} has {os.path.getsize(dep_file)} bytes, "
                                      f"expected {dep_size}.", file)

        if 'hash' in dep_headers[key]:
            dep_hash = dep_headers[key]['hash']
            if not calculate_sha256(dep_file) == dep_hash:
                raise DependencyError(f"Dependency {key}: {dep_file} does not have the correct sha256 hash {dep_hash}",
                                      file)

        if 'mtime' in dep_headers[key]:
            dep_date = dep_headers[key]['mtime']
            ti_m = str(int(os.path.getmtime(dep_file) * 1000))   # Milliseconds should be fine, float may differ
            if not ti_m == dep_date:
                raise DependencyError(f"Dependency {key}: {dep_file} changed {ti_m}, expected {dep_date}.",
                                      file)

        try:
            if recursive is True:
                check_dep_header(dep_file, recursive=True, search_next_to_file=search_next_to_file, missing=missing)
            elif isinstance(recursive, int) and recursive > 0:
                check_dep_header(dep_file, recursive=recursive - 1, search_next_to_file=search_next_to_file,
                                 missing=missing)
        except NoDependencyHeaderError:
            pass

    check_generator(file, header_dict)

    return True


def read_header(file):
    """Returns the entries of the header of a file as dict of strings: the "# key: value" lines at its beginning.

    Only the comment lines before the first other line are read, so this is cheap for large files. Comment lines
    that are not of the form "key: value" are skipped.
    """
    header_dict = {}
    with open(file, 'r') as f:
        for line in f:
            if not line.startswith('#'):
                break
            key, sep, value = line[1:].partition(':')
            if sep and key.strip():
                header_dict[key.strip()] = value.strip()
    return header_dict


def format_header(header_dict):
    """Header lines ("# key: value") for a header dict, e.g. of make_header_dict."""
    return "".join([f"# {k}: {v}\n" for k, v in header_dict.items()])


def generator_info(generator):
    """Header entries that tell which program wrote a file, for the name of its (top level) Python package:

        generator: the package name
        generator_version: its version (__version__ of the package if it is imported, else of the installed
            distribution)
        generator_commit: if the package is run from a git checkout, the short hash of the checked out commit, with
            "+modified" if tracked files have uncommitted changes. This identifies the code of development states
            that the version does not tell apart.

    Entries that cannot be determined are left out. The package is not imported for this.
    """
    name = (generator if isinstance(generator, str) else generator.__name__).split('.')[0]
    info = {GENERATOR: name}

    version = getattr(sys.modules.get(name), '__version__', None)
    if version is None:
        for distribution in list(metadata.packages_distributions().get(name, ())) + [name]:
            try:
                version = metadata.version(distribution)
                break
            except metadata.PackageNotFoundError:
                pass
    if version is not None:
        info[GENERATOR_VERSION] = str(version)

    commit = _git_commit(name)
    if commit is not None:
        info[GENERATOR_COMMIT] = commit
    return info


def _git_commit(name):
    try:
        spec = importlib.util.find_spec(name)
        origin = spec.origin if spec.origin not in (None, 'namespace') else list(spec.submodule_search_locations)[0]
        folder = os.path.dirname(origin) if os.path.isfile(origin) else origin

        def git(*args):
            return subprocess.run(('git', '-C', folder) + args, capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()

        # Only if the package itself is under version control, not just some folder above it
        if os.path.isfile(origin):
            git('ls-files', '--error-unmatch', origin)
        elif not git('ls-files', '--', folder):
            return None
        commit = git('rev-parse', '--short', 'HEAD')
        return commit + (MODIFIED if git('status', '--porcelain', '--untracked-files=no') else '')
    except Exception:  # noqa - package not found, no git, not a repository, ...
        return None


def check_generator(file, header_dict=None):
    """Warns (GeneratorMismatchWarning) if the file was written by another version or commit of its generator than
    the one that is installed here, or by code with uncommitted changes. Such a file is valid, but running the
    current code again may not give exactly the same result. Returns True if nothing was found.

    Nothing is checked if the header names no generator, or if the generator is not installed here.
    """
    if header_dict is None:
        header_dict = read_header(file)
    name = header_dict.get(GENERATOR)
    if name is None:
        return True
    messages = []
    written_commit = header_dict.get(GENERATOR_COMMIT)
    if written_commit is not None and written_commit.endswith(MODIFIED):
        messages.append(f"was written by {name} with uncommitted changes (commit {written_commit})")
    try:
        installed = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        installed = False
    if installed:
        here = generator_info(name)
        written_version = header_dict.get(GENERATOR_VERSION)
        if written_version is not None and GENERATOR_VERSION in here and here[GENERATOR_VERSION] != written_version:
            messages.append(f"was written by {name} {written_version}, installed is {here[GENERATOR_VERSION]}")
        if written_commit is not None and GENERATOR_COMMIT in here and here[GENERATOR_COMMIT] != written_commit \
                and not (len(messages) == 1 and here[GENERATOR_COMMIT] + MODIFIED == written_commit):
            messages.append(f"was written by commit {written_commit} of {name}, checked out is "
                            f"{here[GENERATOR_COMMIT]}")
    if messages:
        warnings.warn(f"{file} " + "; ".join(messages), GeneratorMismatchWarning, stacklevel=2)
    return not messages


def make_header(dep_dict=None, do_path_management=True, info=None, size_dep_dict=None, generator=None,
                relative_to=None):
    header_dict = make_header_dict(dep_dict=dep_dict, do_path_management=do_path_management, info=info,
                                   size_dep_dict=size_dep_dict, generator=generator, relative_to=relative_to)
    return format_header(header_dict)


def make_header_dict(dep_dict=None, do_path_management=True, info=None, size_dep_dict=None, generator=None,
                     relative_to=None):
    """Header entries for a file that is made from other files.

    dep_dict: name -> file that the result depends on; recorded with path and sha256 hash.
    size_dep_dict: name -> file that is too large to be hashed (e.g. videos); recorded with path and size in bytes.
    generator: name of the Python package that writes the file (or the package itself). Recorded with its version
        and, if run from a git checkout, its commit; see generator_info().
    info: further entries. Keys must not start with "dep-", and neither keys nor values may contain line breaks.
    relative_to: folder that the file with this header is written to. Dependencies in the same folder are then
        recorded as "./name", so that the files can be moved together (and the header does not depend on where
        they are). Needs do_path_management.
    """
    if dep_dict is None:
        dep_dict = {}

    header_dict = {}
    if generator is not None:
        header_dict.update(generator_info(generator))
    for key, value in (info or {}).items():
        key, value = str(key), str(value)
        if key.startswith('dep-') or ':' in key or '\n' in key or '\n' in value or not key.strip():
            raise ValueError(f"Invalid header entry {key!r}: {value!r}")
        header_dict[key] = value
    header_dict.update(make_dep_header_dict(dep_dict, do_path_management=do_path_management,
                                            relative_to=relative_to))
    if size_dep_dict:
        header_dict.update(make_dep_header_dict(size_dep_dict, do_path_management=do_path_management, hash=False,
                                                size=True, relative_to=relative_to))
    header_dict["header_version"] = header_version

    return header_dict


def make_dep_header_dict(dep_dict, do_path_management=True, mtime=False, hash=True, size=False, relative_to=None):
    header = {}
    for key in dep_dict:
        if do_path_management:
            dep_file = path_management.encode_path(str(dep_dict[key]), relative_to=relative_to)
        else:
            dep_file = dep_dict[key]

        if hash:
            header["dep-file_" + key] = dep_file
            header["dep-hash_" + key] = calculate_sha256(dep_dict[key])

        if size:
            header["dep-file_" + key] = dep_file
            header["dep-size_" + key] = str(os.path.getsize(dep_dict[key]))

        if mtime:
            header["dep-file_" + key] = dep_file
            header["dep-mtime_" + key] = str(int(os.path.getmtime(dep_dict[key]) * 1000))

    return header


def calculate_sha256(file_path):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(1048576), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


class DependencyError(Exception):
    def __init__(self, msg, file):
        self.msg = msg
        self.file = file

class NoDependencyHeaderError(DependencyError):
    pass


class MissingDependencyError(DependencyError):
    """A file that the result was made from is not found (as opposed to: is found, but has changed)."""


class MissingDependencyWarning(UserWarning):
    """In place of a MissingDependencyError, see check_dep_header(missing='warn')."""


class GeneratorMismatchWarning(UserWarning):
    pass
