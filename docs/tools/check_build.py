"""Can a reader build the system from the pages alone?   python docs/tools/check_build.py  (from any folder)

A cell whose first line is a comment with a file name,   # recon3d/register.py   belongs to that file of the reader's own code. Its imports,
functions, classes and constants in capitals are kept; the lines that try them out are not, nor imports that only those lines used. With names behind it,   # recon3d/tsdf.py: fade
only those are kept (and the imports). A build bench adds the file it ends with.
This check walks the pages in the order of the navigator and does what the reader does:

  1. writes the files into an empty folder; a function written a second time replaces the first version
  2. imports every module there, with the repository off the path
  3. looks up every name that the system needs (NEEDS, what recon3d/pipeline.py and the pages of Chapter 40 import, and what the written
     files import from each other):
     which page writes it, and whether that is before the first page that imports it
  4. with --tests, runs the repository's own tests of each module on the reader's version

Exit 1 if a needed name is written nowhere, a file does not import, or a test fails. Names used before the reader writes them, and names
that only other pages import, are listed and do not fail.

  --out DIR        keep the assembled files there (an empty or new folder)
  --from DIR:30,31 take these chapters from another docs folder (pages that are not merged yet)
  --brief          only the totals and the failures
"""
import argparse, ast, builtins, importlib.util, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]; REPO = DOCS.parent
MARK = re.compile(r"\s*# ((?:recon3d|tests)/\w+\.py)(?:: ([\w., ]+))?[ \t]*\n")

# From raw files to a scored map: the names that the steps of the system call. Everything these need in turn is found from the files.
NEEDS = {
    "pcd": "pcd_header read_pcd xyz",
    "spires": "ROOT SEQ seq_dir tls_path T_BASE_LIDAR T_BASE_IMU tum imu interp Sweeps deskew dual_duplicate_mask sweep_in_lidar_frame",
    "se3": "skew quat_to_rot rot_to_quat qmul exp_so3 log_so3 left_jacobian exp_se3 log_se3 make inv apply apply_dir slerp point_jacobian point_cov",
    "cloud": "thin", "voxels": "pack unpack ray_keys",
    "register": "Fit transform kabsch normals exp plane_system observability observable_step covariance icp difference",
    "coarse": "features mutual_pairs kabsch_batch draws_needed ransac coarse",
    "estimate": "least_squares believable predict update",
    "deskew": "returns place mean_rates displacement bin_centres constant_velocity integrate gyro_poses slots",
    "odometry": "read_sweep first_per_cell LocalMap deskew twist_between register_to_map Odometry ate drift",
    "inertial": "Noise State Summary steps preintegrate predict correct_with_pose register_with_prior path deskew_along start InertialOdometry",
    "graph": "Edge linearize solve solve_robust keyframes odometry_edges carry describe_place loop_candidates",
    "accumulate": "voxel_keys table merge accumulate lookup keep_dense",
    "occupancy": "logodds chance HIT CROSS tally",
    "tsdf": "ramp add crossing updates fuse mesh",
    "metrics": "distances scores block_key paired_boot detectable ate",
}
# The tests of a module where they do not carry its name.
TESTS = {"pcd": ["test_ch11"], "spires": ["test_ch01", "test_ch10"], "se3": ["test_ch04"], "metrics": ["test_metrics", "test_ch12"],
         "voxels": ["test_ch17", "test_accumulate"], "cloud": ["test_register"], "geom": ["test_ch05"], "runrec": ["test_ch02"]}


def pages(docs):
    """The pages of the site in the order of the navigator, as paths relative to docs."""
    text = (docs / "_quarto.yml").read_text(); text = text[text.index("sidebar:"):]
    seen = dict.fromkeys(re.findall(r'^\s*-?\s*(?:href:\s*)?-?\s*"([^"]+\.qmd)"', text, re.M))
    return [p for p in seen if (docs / p).exists()]


def cells(src):
    """(position, code, kept or not, executed or not) of every visible Python cell; the solution of an exercise is not the page's code."""
    for m in re.finditer(r"^(`{3,})(\{python\}|python|\{\.python[^\n}]*\})[^\n]*\n(.*?)^\1[ \t]*$", src, re.S | re.M):
        body = re.sub(r"^\s*#\|.*\n", "", m[3], flags=re.M)
        if re.search(r"^#\| (include|echo): false", m[3], re.M):
            continue
        yield m.start(), body


def bench(page, name):
    """The name of the file a bench builds and its last state, from the source of the bench."""
    f = page.parent / "walk" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("bench", f); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
    last = [s["file"] for s in w.STEPS if s.get("file")]
    return getattr(w, "FILE", None), last[-1] if last else ""


def names_of(node):
    """The names a top-level statement gives the file, or None if the statement only tries something out."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
        t = node.targets[0].value                                             # Odometry.step = step: a method written again
        return [f"{t.id}.{node.targets[0].attr}"] if isinstance(t, ast.Name) and t.id[:1].isupper() else None
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        got = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        return got if got and all(re.fullmatch(r"_?[A-Z][A-Z0-9_]*", g) for g in got) else None
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return []
    return None


def imported(tree):
    """{(module, name)} that code takes from recon3d, through `from recon3d.x import y` or an alias of the module; name None: the module."""
    out, alias = set(), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "recon3d":
            for a in n.names:
                alias[a.asname or a.name] = a.name; out.add((a.name, None))
        elif isinstance(n, ast.ImportFrom) and (n.module or "").startswith("recon3d."):
            out |= {(n.module[8:], a.name) for a in n.names}
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("recon3d."):
                    alias[a.asname or a.name] = a.name[8:]; out.add((a.name[8:], None))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
            out.add((alias[n.value.id], n.attr))
    return out


class File:
    """One file of the reader: its pieces in order, and the page that wrote each name last."""
    def __init__(self):
        self.imports, self.pieces, self.where = [], [], {}

    def add(self, code, page, at, only=None, module=None):
        for node in ast.parse(code).body:
            names = names_of(node)
            if names is None or (names and only and not set(names) & set(only)):
                continue
            if isinstance(node, ast.ImportFrom) and node.module == module:       # what a page takes from the file is in the file
                continue
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
            text = "\n".join(code.split("\n")[first:node.end_lineno])
            if not names:
                if text not in self.imports:
                    self.imports.append(text)
                continue
            old = [k for k, (g, _) in enumerate(self.pieces) if set(g) & set(names)]
            if old:
                self.pieces[old[0]] = (names, text)                             # a second version takes the place of the first
            else:
                self.pieces.append((names, text))
            for g in names:
                self.where.setdefault(g, []).append((at, page))

    def text(self):
        body = "\n".join(t for _, t in self.pieces); used = set(re.findall(r"\w+", body))    # an import that only the experiments needed stays out
        given = lambda i: {(a.asname or a.name).split(".")[0] for n in ast.parse(i.strip()).body for a in n.names}
        keep = [i for i in self.imports if "__future__" in i or given(i) & used]; future = [i for i in keep if "__future__" in i]
        return "\n".join(future + [i for i in keep if i not in future]) + "\n\n\n" + "\n\n\n".join(t for _, t in self.pieces) + "\n"


def undefined(code):
    """Names a file uses and nothing in it defines: found without running it, so a missing import inside a function shows too."""
    tree = ast.parse(code); made = set(dir(builtins)) | {"__file__", "__name__"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            made.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            made.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            made |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.arg):
            made.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            made.add(n.name)
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in made})


def collect(root):
    """Files the pages write, and every use of a recon3d name on a page: {(module, name): [(position, page), ...]}."""
    files, uses, bad = {}, {}, []
    for k, p in enumerate(pages(DOCS)):
        path = root(p); src = path.read_text(); found = []
        for m in re.finditer(r"include _walk-([\w-]+)\.html", src):
            name, code = bench(path, m[1])
            if (name or "").endswith(".py") and code:
                found.append((m.start(), name, code, None))
        for at, code in cells(src):
            m = MARK.match(code)
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                if m:
                    bad.append(f"{p}: the cell for {m[1]} does not parse: {e}")
                continue                                                      # a shell line or an exercise with gaps
            for u in imported(tree):
                uses.setdefault(u, []).append(((k, at), p))
            if m:
                found.append((at, m[1], code, re.split(r"[, ]+", m[2].strip()) if m[2] else None))
        for at, name, code, only in sorted(found, key=lambda q: q[0]):
            files.setdefault(name, File()).add(code, p, (k, at), only, name[:-3].replace("/", "."))
    return files, uses, bad


def run(cmd, folder, **env):
    e = {q: v for q, v in os.environ.items() if q != "PYTHONPATH"}; e.update(env)
    r = subprocess.run(cmd, cwd=folder, env=e, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out"); a.add_argument("--tests", action="store_true"); a.add_argument("--brief", action="store_true")
    a.add_argument("--from", dest="other", action="append", default=[]); a = a.parse_args(); other = {}
    for o in a.other:
        d, chapters = o.rsplit(":", 1); other |= {c.zfill(2): Path(d) for c in chapters.split(",")}
    files, uses, bad = collect(lambda p: (other.get(p[:2], DOCS) / p) if (other.get(p[:2], DOCS) / p).exists() else DOCS / p)
    short = lambda p: p.split("/")[0][:2] + "/" + p.split("/")[-1][:-4]

    folder = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="build-")); folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        sys.exit(f"{folder} is not empty")
    (folder / "recon3d").mkdir(); (folder / "recon3d/__init__.py").write_text(""); (folder / "tests").mkdir()
    for name, f in files.items():
        (folder / name).write_text(f.text())
        u = undefined(f.text())
        if u:
            bad.append(f"{name} uses {', '.join(u)}, which nothing in it defines or imports")
    modules = {n[8:-3]: f for n, f in files.items() if n.startswith("recon3d/")}
    print(f"{len(files)} files written from the pages: " + ", ".join(f"{n} ({len(f.where)})" for n, f in sorted(files.items())))

    for m in sorted(modules):                                                 # -I: neither this folder's path nor PYTHONPATH is searched
        code = f"import sys; sys.path.insert(0, {str(folder)!r}); import recon3d.{m} as M; assert M.__file__.startswith({str(folder.resolve())!r}) or M.__file__.startswith({str(folder)!r})"
        rc, out = run([sys.executable, "-I", "-c", code], folder)
        if rc:
            bad.append(f"recon3d/{m}.py does not import: {out.strip().splitlines()[-1]}")

    need = {(m, n): "the system" for m, s in NEEDS.items() for n in s.split()}
    for (m, n), where in uses.items():
        if n and any(p.startswith("40-") for _, p in where):
            need.setdefault((m, n), "Chapter 40")
    whole = REPO / "recon3d/pipeline.py"                                      # the capstone: the same modules, imported with a dot
    if whole.exists():
        for m, n in imported(ast.parse(re.sub(r"^from \.(\w*) import", lambda q: "from recon3d" + ("." + q[1] if q[1] else "") + " import", whole.read_text(), flags=re.M))):
            if n:
                need.setdefault((m, n), "recon3d/pipeline.py")
    for name, f in files.items():
        for m, n in imported(ast.parse(f.text())):
            if n:
                need.setdefault((m, n), name)
    here = lambda m, n: m in modules and n in modules[m].where
    missing = sorted(k for k in need if not here(*k)); late = []
    for k in sorted(need):
        if here(*k):
            first = min((x for x in uses.get(k, [])), default=None); made = modules[k[0]].where[k[1]][0]
            if first and first[0] < made[0]:
                late.append((k, short(first[1]), short(made[1])))
    if not a.brief:
        for m in sorted({k[0] for k in need}):
            print(f"\nrecon3d/{m}.py")
            by = {}
            for n in sorted(q[1] for q in need if q[0] == m):
                by.setdefault(short(modules[m].where[n][-1][1]) if here(m, n) else "MISSING", []).append(n)
            for w, ns in by.items():
                print(f"  {w:42s} {' '.join(ns)}")
    print(f"\n{len(need)} names needed, {len(need) - len(missing)} written on a page, {len(missing)} missing; {len(late)} used on a page before the one that writes them")
    if late and not a.brief:
        for (m, n), u, w in late:
            print(f"  {m}.{n}: used in {u}, written in {w}")
    extra = sorted(k for k in uses if k[1] and k not in need and not here(*k))
    print(f"{len(extra)} further names that only other pages import are written nowhere" + (": " + ", ".join(".".join(k) for k in extra) if extra and not a.brief else ""))
    for m in sorted({k[0] for k in missing}):
        bad.append(f"MISSING in {m}.py: " + ", ".join(f"{n} ({need[(q, n)]})" if need[(q, n)] != "the system" else n for q, n in missing if q == m))

    if a.tests:
        shutil.copytree(REPO / "labs", folder / "labs", ignore=shutil.ignore_patterns("__pycache__"))
        for d in ("results", "configs", "docs", "data"):                        # what the tests read besides the modules
            if (REPO / d).exists():
                (folder / d).symlink_to(REPO / d)
        for t in (REPO / "tests").glob("*.py"):                                 # some tests borrow from one another
            (folder / "tests" / t.name).write_text(t.read_text())
        git = ["git", "-C", str(folder), "-c", "user.name=reader", "-c", "user.email=reader@example.org"]
        for c in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "start"]):       # the reader's code is in a repository of its own
            subprocess.run(git + c, check=False)
        lent = sorted(p.stem for p in (REPO / "recon3d").glob("*.py") if p.stem not in modules and p.stem != "__init__")
        for m in lent:                                                          # the labs that the tests compare with import these too
            (folder / f"recon3d/{m}.py").write_text((REPO / f"recon3d/{m}.py").read_text())
        print("\ntests, on the reader's modules; from the repository, because no page writes them: " + ", ".join(lent))
        for m in sorted(modules):
            for t in TESTS.get(m, [f"test_{m}"]):
                if not (REPO / "tests" / f"{t}.py").exists():
                    print(f"  {m:12s} no tests/{t}.py"); continue
                rc, out = run([sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", f"tests/{t}.py"], folder, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(folder))
                print(f"  {m:12s} {t}: {(out.strip().splitlines() or ['no output'])[-1]}")
                if rc:
                    why = [l for l in out.splitlines() if l.startswith(("E  ", "FAILED", "ERROR"))][:4]
                    bad.append(f"the reader's {m}.py fails tests/{t}.py: " + " | ".join(w[:160] for w in why))
    print("\n" + ("every needed name is written on a page, and the files import" + (" and pass the tests" if a.tests else "") if not bad else "FAIL\n  " + "\n  ".join(bad)))
    print(f"assembled in {folder}"); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
