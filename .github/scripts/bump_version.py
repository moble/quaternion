"""Choose the version number of the next release.

The current version is read from src/quaternion/__init__.py, and the bump is
chosen from the commit messages in the JSON list in the environment variable
COMMIT_MESSAGES.  The largest one mentioned in any commit wins:

    #major           2.3.4 -> 3.0.0
    #minor           2.3.4 -> 2.4.0
    #patch           2.3.4 -> 2.3.5   (the default, if nothing else is given)

Adding #dev (or #pre) makes a development release instead:

    #dev             2.3.4 -> 2.3.5.dev0,  2.3.5.dev0 -> 2.3.5.dev1
    #minor #dev      2.3.4 -> 2.4.0.dev0

and a plain #patch (or no tag at all) after a development release completes it:
2.3.5.dev1 -> 2.3.5.  The new version is printed.  When run in GitHub Actions,
the new version and whether it is a prerelease are also written to
GITHUB_OUTPUT.  No files are changed; that is done by update_versions.py.

This is adapted from the script of the same name in moble/GWFrames.

"""

import json
import os
import re
import sys
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parents[2] / "src" / "quaternion" / "__init__.py"
VERSION_LINE = re.compile(r'^__version__ *= *"([^"]+)"', re.MULTILINE)
VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:\.dev(\d+))?$")


def current_version():
    match = VERSION_LINE.search(VERSION_FILE.read_text(encoding="utf-8"))
    if not match:
        sys.exit(f"Could not find the version in {VERSION_FILE}")
    return match.group(1)


def bump(version, messages):
    match = VERSION.match(version)
    if not match:
        sys.exit(f"Cannot bump version '{version}'; expected X.Y.Z or X.Y.Z.devN")
    major, minor, patch = (int(x) for x in match.group(1, 2, 3))
    dev = match.group(4)
    text = "\n".join(messages)

    def tagged(*names):
        return any(re.search(rf"#{name}\b", text, re.IGNORECASE) for name in names)

    want_dev = tagged("dev", "pre", "prerelease")
    if tagged("major"):
        new = f"{major + 1}.0.0"
    elif tagged("minor"):
        new = f"{major}.{minor + 1}.0"
    elif dev is not None:
        # Continue the development series, or complete it
        if want_dev:
            return f"{major}.{minor}.{patch}.dev{int(dev) + 1}"
        return f"{major}.{minor}.{patch}"
    else:
        new = f"{major}.{minor}.{patch + 1}"
    return f"{new}.dev0" if want_dev else new


def write_outputs(version):
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as f:
            f.write(f"new_version={version}\n")
            f.write(f"prerelease={'true' if '.dev' in version else 'false'}\n")


if __name__ == "__main__":
    messages = json.loads(os.environ.get("COMMIT_MESSAGES") or "[]")
    version = bump(current_version(), messages)
    write_outputs(version)
    print(version)
