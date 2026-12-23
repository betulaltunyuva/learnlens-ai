"""Write requirements.lock: exact installed versions of the dependency closure of requirements.txt."""
from importlib import metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

def env_variants():
    # Evaluate markers for both CI (Linux) and local (Windows) so neither misses a dependency.
    base = {"python_version": "3.10", "python_full_version": "3.10.0", "implementation_name": "cpython",
            "platform_python_implementation": "CPython", "extra": ""}
    yield {**base, "sys_platform": "linux", "platform_system": "Linux", "os_name": "posix"}
    yield {**base, "sys_platform": "win32", "platform_system": "Windows", "os_name": "nt"}

direct = []
for line in open("requirements.txt", encoding="utf-8"):
    line = line.split("#")[0].strip()
    if line:
        direct.append(Requirement(line))

seen, queue, missing = {}, [(r, frozenset()) for r in direct], []
while queue:
    req, extras = queue.pop()
    name = canonicalize_name(req.name)
    try:
        dist = metadata.distribution(req.name)
    except metadata.PackageNotFoundError:
        missing.append(req.name)
        continue
    new_extras = set(req.extras) | set(extras)
    key = name
    if key in seen and new_extras <= seen[key][1]:
        continue
    seen[key] = (dist.version, new_extras | (seen.get(key, (None, set()))[1]))
    for spec in dist.requires or []:
        sub = Requirement(spec)
        ok = False
        if sub.marker is None:
            ok = True
        else:
            for env in env_variants():
                for extra in [""] + sorted(seen[key][1]):
                    if sub.marker.evaluate({**env, "extra": extra}):
                        ok = True
        if ok:
            queue.append((sub, frozenset(sub.extras)))

lines = ["# Exact versions LearnLens was tested with (Python 3.10).",
         "# Generated from requirements.txt and the tested environment; CI installs this file.",
         "# Regenerate after changing requirements.txt:  python scripts/make_lock.py", ""]
lines += sorted(f"{metadata.distribution(n).metadata['Name']}=={v}" for n, (v, _) in seen.items())
open("requirements.lock", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print(len(seen), "packages; not installed:", missing)
