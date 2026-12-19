"""Read-only Studio routes for inspecting vpc-waveguide-design/1 and results/1 files."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_OPTIONAL_PROCS: dict[str, dict] = {}


def _ensure_repo_root(service) -> Path:
    ws_root = Path(service.root).resolve().parent
    if not (ws_root / "waveguide_solver").is_dir():
        ws_root = Path(__file__).resolve().parents[4]
    if str(ws_root) not in sys.path:
        sys.path.insert(0, str(ws_root))
    return ws_root


def resolve_output_root(service) -> Path:
    custom = getattr(service, "waveguide_output_root", None) or os.environ.get("WAVEGUIDE_OUTPUT_DIR")
    if custom:
        return Path(custom).resolve()
    root = Path(service.root).resolve()
    candidate = root.parent / "output"
    if candidate.is_dir():
        return candidate
    return root / "output"


def _safe_segment(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    if not _SAFE_NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError("Invalid folder or design name")
    return value


def _is_design_file(path: Path) -> bool:
    if not path.is_file() or path.suffix != ".json":
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("format") == "vpc-waveguide-design/1"
    except Exception:
        return False


def _discover_folders(output_root: Path) -> list[Path]:
    if not output_root.is_dir():
        return []
    folders: list[tuple[int, float, Path]] = []
    # Check output_root itself and immediate subdirectories; prefer folders with results.json
    candidates = [output_root] + [p for p in output_root.iterdir() if p.is_dir()]
    for folder in candidates:
        designs = [f for f in folder.iterdir() if _is_design_file(f)]
        if designs:
            has_results = 1 if (folder / "results.json").is_file() else 0
            newest = max(f.stat().st_mtime for f in designs)
            folders.append((has_results, newest, folder))
    folders.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [f for _, _, f in folders]


def _pick_folder(output_root: Path, folder_name: str | None) -> tuple[Path | None, list[Path]]:
    folders = _discover_folders(output_root)
    if not folders:
        return None, []
    safe = _safe_segment(folder_name)
    if safe is None:
        return folders[0], folders
    for f in folders:
        if f.name == safe:
            return f, folders
    raise KeyError(f"Unknown waveguide folder: {safe}")


def list_waveguide_designs(service, folder_name: str | None = None) -> dict:
    output_root = resolve_output_root(service)
    selected, folders = _pick_folder(output_root, folder_name)
    if selected is None:
        return {"folder": None, "folders": [], "designs": [], "has_results": False}
    designs = []
    for f in sorted(selected.glob("*.json")):
        if not _is_design_file(f):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        designs.append({
            "name": f.stem,
            "filename": f.name,
            "layout": data.get("layout"),
            "kind": data.get("kind"),
            "wall": data.get("wall"),
            "holes": len(data.get("triangles", [])),
            "path_length_source_to_monitor": data.get("path_length_source_to_monitor"),
        })
    results_path = selected / "results.json"
    return {
        "folder": selected.name,
        "folders": [f.name for f in folders],
        "designs": designs,
        "has_results": results_path.is_file(),
    }


def get_waveguide_design(service, name: str, folder_name: str | None = None) -> dict:
    safe_name = _safe_segment(name)
    if not safe_name:
        raise KeyError("Missing design name")
    output_root = resolve_output_root(service)
    selected, _ = _pick_folder(output_root, folder_name)
    if selected is None:
        raise KeyError("No waveguide output folders found")
    target = selected / (safe_name if safe_name.endswith(".json") else f"{safe_name}.json")
    if not _is_design_file(target):
        raise KeyError(f"Unknown design: {safe_name}")
    return json.loads(target.read_text(encoding="utf-8"))


def get_waveguide_results(service, folder_name: str | None = None) -> dict:
    output_root = resolve_output_root(service)
    selected, _ = _pick_folder(output_root, folder_name)
    if selected is None:
        return {"available": False}
    results_path = selected / "results.json"
    if not results_path.is_file():
        return {"available": False, "folder": selected.name}
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    edge_sweep_path = selected / "edge_bands.json"
    edge_sweep = None
    if edge_sweep_path.is_file():
        edge_sweep = json.loads(edge_sweep_path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "folder": selected.name,
        "results": payload,
        "edge_sweep": edge_sweep,
    }


def _parse_builder_payload(body: dict) -> dict:
    if not isinstance(body, dict):
        raise ValueError("Builder request must be a JSON object")
    tab = str(body.get("tab", "forward"))
    if tab not in ("forward", "inverse"):
        raise ValueError("tab must be 'forward' or 'inverse'")
    a_um = float(body.get("a_um", 242.5))
    if not math.isfinite(a_um) or a_um <= 0.0:
        raise ValueError("a_um must be positive and finite")
    layout = str(body.get("layout", "zbend"))
    if layout not in ("straight", "zbend", "custom"):
        raise ValueError("layout must be 'straight', 'zbend', or 'custom'")
    cladding_rows = int(body.get("cladding_rows", 12))
    if not 4 <= cladding_rows <= 24:
        raise ValueError("cladding_rows must be between 4 and 24")
    bend_rows = int(body.get("bend_rows", 8))
    if not 2 <= bend_rows <= 20:
        raise ValueError("bend_rows must be between 2 and 20")
    pml = float(body.get("pml", 5.0))
    if not math.isfinite(pml) or not 1.0 <= pml <= 12.0:
        raise ValueError("pml must be between 1.0 and 12.0")
    path_len = float(body.get("path_length_source_to_monitor", 25.5))
    if not math.isfinite(path_len) or path_len < 10.0:
        raise ValueError("path_length_source_to_monitor must be >= 10.0")
    leg1_raw = body.get("leg1_a")
    leg1_a = float(leg1_raw) if leg1_raw not in (None, "") else None

    source_raw = body.get("source")
    source = None
    if source_raw is not None:
        if not isinstance(source_raw, list) or len(source_raw) != 2:
            raise ValueError("source must be [x_a, y_a]")
        source = [float(source_raw[0]), float(source_raw[1])]

    waypoints = body.get("waypoints")
    segments = body.get("segments")
    return {
        "tab": tab,
        "a_um": a_um,
        "layout": layout,
        "L1_um": body.get("L1_um"),
        "L2_um": body.get("L2_um"),
        "target_f1_GHz": body.get("target_f1_GHz"),
        "target_f2_GHz": body.get("target_f2_GHz"),
        "waypoints": waypoints,
        "segments": segments,
        "path_length_source_to_monitor": path_len,
        "bend_rows": bend_rows,
        "leg1_a": leg1_a,
        "cladding_rows": cladding_rows,
        "pml": pml,
        "source": source,
    }


def _resolve_builder_sides(params: dict, builder_mod) -> tuple[float, float, dict | None]:
    if params["tab"] == "inverse":
        f1 = params.get("target_f1_GHz")
        f2 = params.get("target_f2_GHz")
        if f1 is None or f2 is None:
            raise ValueError("Provide target_f1_GHz and target_f2_GHz for inverse tab")
        inv = builder_mod.propose_gp_edges(float(f1), float(f2), a_um=params["a_um"])
        return float(inv["L1_um"]), float(inv["L2_um"]), inv
    l1_raw, l2_raw = params.get("L1_um"), params.get("L2_um")
    if l1_raw is None or l2_raw is None:
        raise ValueError("Provide L1_um and L2_um in micrometres")
    l1, l2 = float(l1_raw), float(l2_raw)
    if not (math.isfinite(l1) and math.isfinite(l2) and l1 > 0.0 and l2 > 0.0):
        raise ValueError("L1_um and L2_um must be positive finite numbers")
    return l1, l2, None


def builder_preview(service, body: dict) -> dict:
    _ensure_repo_root(service)
    from waveguide_solver import builder as B

    params = _parse_builder_payload(body)
    l1, l2, inv_info = _resolve_builder_sides(params, B)
    preview = B.build_builder_preview(
        l1, l2,
        a_um=params["a_um"],
        layout=params["layout"],
        waypoints=params["waypoints"],
        segments=params["segments"],
        path_length_source_to_monitor=params["path_length_source_to_monitor"],
        bend_rows=params["bend_rows"],
        leg1_a=params["leg1_a"],
        cladding_rows=params["cladding_rows"],
        pml=params["pml"],
        source=params["source"],
    )
    if inv_info is not None:
        preview["inverse_proposal"] = inv_info
    preview["edge_bands_status"] = "not_computed"
    preview["valley_chern_status"] = "not_computed"
    return preview


def builder_export_zip(service, body: dict) -> tuple[str, bytes]:
    _ensure_repo_root(service)
    from waveguide_solver import builder as B
    from waveguide_solver import comsol_export as CE

    kind = str((body or {}).get("kind", "topological"))
    if kind not in ("topological", "conventional"):
        raise ValueError("Export kind must be 'topological' or 'conventional'")
    params = _parse_builder_payload(body)
    l1, l2, _ = _resolve_builder_sides(params, B)
    design = B.build_device_from_spec(
        l1, l2, kind,
        a_um=params["a_um"],
        layout=params["layout"],
        waypoints=params["waypoints"],
        segments=params["segments"],
        path_length_source_to_monitor=params["path_length_source_to_monitor"],
        bend_rows=params["bend_rows"],
        leg1_a=params["leg1_a"],
        cladding_rows=params["cladding_rows"],
        pml=params["pml"],
        source=params["source"],
    )
    data = CE.comsol_pair_zip_bytes(design)
    fname = f"comsol_straight_{kind}.zip" if params["layout"] == "straight" else f"comsol_pair_{params['layout']}_{kind}.zip"
    return fname, data


def start_optional_waveguide_job(service, body: dict) -> dict:
    """Start optional background edge_bands or |C_v| check in .venvs/waveguide only on click."""
    ws_root = _ensure_repo_root(service)
    if not isinstance(body, dict):
        raise ValueError("Expected JSON object")
    action = str(body.get("action", "valley_chern"))
    if action not in ("valley_chern", "edge_bands"):
        raise ValueError("action must be 'valley_chern' or 'edge_bands'")
    l1_um = float(body["L1_um"])
    l2_um = float(body["L2_um"])
    a_um = float(body.get("a_um", 242.5))
    py_exe = ws_root / ".venvs" / "waveguide" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        raise ValueError("FEM environment (.venvs/waveguide) is not present for optional background compute")

    jid = uuid.uuid4().hex[:12]
    out_dir = resolve_output_root(service) / "builder_optional_jobs" / jid
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{action}.json"
    scale = 242.5 / a_um
    l1_242, l2_242 = l1_um * scale, l2_um * scale
    if action == "valley_chern":
        code = (
            "import json, pathlib; "
            "from waveguide_solver import geometry as G, bulk as BK; "
            f"x1, x2 = G.x_from_sides_um({l1_242!r}, {l2_242!r}); "
            "r = BK.valley_chern_number(x1, x2, h=0.05, n_grid=24); "
            "b = BK.evaluate_geometry('builder_cv', "
            f"{l1_242!r}, {l2_242!r}); "
            f"s = {scale!r}; "
            "out = {'action':'valley_chern','abs_Cv': r['abs_C_v'],'Cv': r['C_v_K'],"
            "'f1_max_FEM_GHz': b['fem_f1_max']*s, 'f2_min_FEM_GHz': b['fem_f2_min']*s}; "
            f"pathlib.Path({str(out_file)!r}).write_text(json.dumps(out), encoding='utf-8')"
        )
    else:
        code = (
            "import json, pathlib; "
            "from waveguide_solver import geometry as G, bulk as BK, supercell as SC; "
            f"x1, x2 = G.x_from_sides_um({l1_242!r}, {l2_242!r}); "
            f"b = BK.evaluate_geometry('builder_eb', {l1_242!r}, {l2_242!r}); "
            "gap = (b['fem_f1_max'], b['fem_f2_min']); "
            "sw = SC.sweep_edge_bands(x1, x2, gap, n=8, h=0.05, n_phi=19, workers=2, include_bulk=False); "
            "an = SC.analyze_wall_modes(sw); "
            f"s = {scale!r}; w1 = an['W1']; "
            "out = {'action':'edge_bands','single_mode_GHz':[v*s for v in w1['single_mode_GHz']] if w1['single_mode_GHz'] else None,"
            "'f_at_K_GHz': w1['f_at_K_GHz']*s if w1['f_at_K_GHz'] else None, 'n_g_at_K': w1['n_g_at_K']}; "
            f"pathlib.Path({str(out_file)!r}).write_text(json.dumps(out), encoding='utf-8')"
        )
    proc = subprocess.Popen([str(py_exe), "-c", code], cwd=str(ws_root))
    _OPTIONAL_PROCS[jid] = {"proc": proc, "out_file": out_file, "action": action}
    return {"job_id": jid, "action": action, "status": "running"}


def get_optional_waveguide_job(job_id: str) -> dict:
    safe_id = _safe_segment(job_id)
    if not safe_id or safe_id not in _OPTIONAL_PROCS:
        raise KeyError("Unknown optional job")
    rec = _OPTIONAL_PROCS[safe_id]
    out_file = rec["out_file"]
    if out_file.is_file():
        return {"job_id": safe_id, "status": "complete", "result": json.loads(out_file.read_text(encoding="utf-8"))}
    rc = rec["proc"].poll()
    if rc is not None and rc != 0:
        return {"job_id": safe_id, "status": "failed", "error": f"Worker exited with code {rc}"}
    return {"job_id": safe_id, "status": "running"}
