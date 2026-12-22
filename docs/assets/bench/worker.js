// Python in a background thread, so the page stays usable and a run can be stopped by ending the thread.
var V = "0.29.5", CDN = "https://cdn.jsdelivr.net/pyodide/v" + V + "/full/", py, spaces = [];
onmessage = async function (e) {
  var m = e.data;
  try {
    if (m.type === "start") {
      importScripts(CDN + "pyodide.js"); postMessage({ type: "note", text: "Loading Python. The first time takes longer…" });
      py = await loadPyodide({ indexURL: CDN }); postMessage({ type: "note", text: "Loading " + m.needs.join(", ") + "…" });
      await py.loadPackage(m.needs);
      py.FS.writeFile("core.py", await (await fetch(m.base + "core.py")).text());
      await py.runPythonAsync("import sys, json, copy; sys.path.insert(0, '.'); import core\nspaces = []");
      if (m.data) py.globals.set("DATA", py.toPy(await (await fetch(m.data)).arrayBuffer()));
      py.globals.set("setup", m.setup); py.globals.set("steps_json", JSON.stringify(m.steps));
      await py.runPythonAsync("steps = json.loads(steps_json); first = {}\nif 'DATA' in globals(): first['DATA'] = bytes(DATA)\nexec(setup, first); spaces.append(first)");
      postMessage({ type: "ready" });
    } else if (m.type === "run") {
      // every step starts from the recorded solutions of the steps before it, so an earlier slip cannot spoil a later one
      py.globals.set("code", m.code);
      for (var n = py.runPython("len(spaces)"); n <= m.step; n++) {
        postMessage({ type: "note", text: "Running steps 1 to " + m.step + " with the course's solutions first: " + n });
        await py.runPythonAsync("ns = dict(spaces[-1]); core.run(steps[len(spaces) - 1], steps[len(spaces) - 1]['solution'], ns); spaces.append(ns)");
      }
      postMessage({ type: "running" }); py.globals.set("k", m.step);
      var r = await py.runPythonAsync("json.dumps(core.run(steps[k], code, dict(spaces[k])))");
      postMessage({ type: "result", id: m.id, result: JSON.parse(r) });
    }
  } catch (err) { postMessage({ type: "fail", id: m.id, text: String(err.message || err).split("\n").slice(-2).join(" ") }); }
};
