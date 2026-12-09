"""invoice ocr (paddleocr) → html directly or via llm (openrouter, ollama), with per-stage metrics."""
from contextlib import contextmanager
from datetime import datetime
from functools import cache
from html import escape
import json
import os
from pathlib import Path
import re
import threading
import time

from bs4 import BeautifulSoup
import psutil

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
RUNS_DIR = BASE_DIR / "runs"

# for prompt versioning
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1-base") # base project: v1-base // for yaml experiment: v2-yaml-experiment
PROMPT_DIR = BASE_DIR / "prompts" / PROMPT_VERSION

def load_prompt(filename):
    path = PROMPT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    return path.read_text(encoding="utf-8")
# ----------------------

SUPPORTED_INPUTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pdf"}
LLM_URLS = {"openrouter": "https://openrouter.ai/api/v1", "ollama": "http://localhost:11434/v1"}
MODELS = {"openrouter": "qwen/qwen3.8-27b",  # paid; the :free version left openrouter
          "ollama": "qwen2.5vl:7b"}  # runs on the colab gpu, free
VLM_MAX_SIDE = 1600  # qwen2.5-vl spends ~1 token per 28×28 px; a 300 dpi capture overflows the context
HTML_SUFFIX = {"compact": "_html.html", "markdown": "_from_md_html.html", "full_json": "_from_full_json_html.html"}

# ---------- metrics ----------

records, _active = [], []


@contextmanager
def stage(name):
    """measures time, cpu, peak ram and llm tokens of a stage."""
    record = {"stage": name, "peak_ram_mb": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    stop, process = threading.Event(), psutil.Process()

    def sample():  # ru_maxrss reported 7.9 GB where rss sampling saw 1.9 GB
        while True:
            record["peak_ram_mb"] = max(record["peak_ram_mb"], process.memory_info().rss / 2**20)
            if stop.wait(.05):
                return

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    _active.append(record)
    cpu, started = time.process_time(), time.perf_counter()
    try:
        yield record
    finally:
        _active.pop()
        stop.set()
        sampler.join()
        record.update(seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu)
        records.append(record)


def record_llm(tokens_in, tokens_out, cost=0.0):
    if _active:
        _active[-1]["tokens_in"] += tokens_in or 0
        _active[-1]["tokens_out"] += tokens_out or 0
        _active[-1]["cost_usd"] += float(cost or 0)


def summary():
    import pandas as pd

    table = pd.DataFrame(records).groupby("stage", sort=False).agg(
        calls=("seconds", "size"), seconds=("seconds", "sum"), cpu_seconds=("cpu_seconds", "sum"),
        peak_ram_mb=("peak_ram_mb", "max"), tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"),
        cost_usd=("cost_usd", "sum"))
    table.insert(2, "cpu_%", 100 * table.pop("cpu_seconds") / table.seconds)
    return table


def report(label="pipeline"):
    """prints the summary, saves it to runs/metrics_<timestamp>.json and clears the measurements."""
    if not records:
        return None
    table = summary()
    print(table.round(4).to_string())
    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"metrics_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps({"label": label, "cpu_count": os.cpu_count(), "stages": records,
                                "summary": table.reset_index().to_dict("records")},
                               indent=2, default=lambda value: value.item()), encoding="utf-8")
    records.clear()
    print(f"Metrics: {path}")
    return path

# ---------- ocr ----------


def extract_zip(archive_path, destination):
    """extracts a zip of invoices (skips the mac __MACOSX folder) and returns the extracted folder."""
    import zipfile

    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(destination, [m for m in archive.namelist() if not m.startswith("__MACOSX")])
    return destination


def result_directories(results_dir):
    """splits intermediates and final htmls into output/intermediarios and output/html."""
    root = Path(results_dir).resolve()
    if not root.is_relative_to(OUTPUT_DIR):
        return root / "intermediarios", root / "html"
    relative = root.relative_to(OUTPUT_DIR)
    if relative.parts and relative.parts[0] in {"html", "intermediarios"}:
        relative = Path(*relative.parts[1:])
    return OUTPUT_DIR / "intermediarios" / relative, OUTPUT_DIR / "html" / relative


def input_order(path, root):
    """prioritizes higher-resolution images."""
    first = path.relative_to(root).parts[0]
    return -int(first) if first in {"100", "150", "200", "300"} else 0, str(path.relative_to(root))


def select_inputs(root, dpi=None, limit=0):
    files = sorted((path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_INPUTS
                    and (not dpi or path.relative_to(root).parts[0] == str(dpi))), key=lambda p: input_order(p, root))
    return files[:limit] if limit else files


# textline_orientation=False: when on, it wrongly rotates lines of landscape invoices and the ocr reads garbage
# (fields 66.7% → 88.9% on invoice 02-1-cinza-300, same time)
def load_engine(lang="pt", doc_orientation=True, textline_orientation=False, det_max_side=1280, cpu_threads=2):
    from paddleocr import PPStructureV3

    return PPStructureV3(
        lang=None if lang == "default" else lang, ocr_version=None if lang == "default" else "PP-OCRv5",
        use_doc_orientation_classify=doc_orientation, use_textline_orientation=textline_orientation,
        use_doc_unwarping=False,  # synthetic captures are already flat
        enable_mkldnn=False,  # onednn fails on paddle 3.3.1 (ConvertPirAttribute2RuntimeAttribute)
        cpu_threads=cpu_threads,  # 2 was the fastest on the i7-1355U
        use_formula_recognition=False, use_chart_recognition=False, use_seal_recognition=False,
        use_table_recognition=True, text_det_limit_side_len=det_max_side, text_det_limit_type="max")


def simplify_result(res):
    """compact json: only type, position and content of each block."""
    data = json.loads(res.json) if isinstance(res.json, str) else res.json
    return [{"id": i, "type": block.get("block_label"), "bbox": block.get("block_bbox"),
             "content": block.get("block_content")}
            for i, block in enumerate(data.get("res", data).get("parsing_res_list", []))]


def prepare_image(source, destination, min_width=0):
    """upscales to min_width; an image already wide enough is returned as is."""
    from PIL import Image

    with Image.open(source) as image:
        if image.width >= min_width:
            return source
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.resize((min_width, round(image.height * min_width / image.width)),
                     Image.Resampling.LANCZOS).convert("RGB").save(destination)
        return destination


def process_file(engine, input_path, input_root, output, min_width=1600, ruled_tables=True):
    """runs ocr on an image or pdf, saves the outputs and returns (folder, status)."""
    relative = input_path.relative_to(input_root)
    folder = result_directories(output)[0] / relative.parent / f"{input_path.stem}_{input_path.suffix[1:].lower()}"
    folder.mkdir(parents=True, exist_ok=True)
    status, started = "ok", time.perf_counter()
    try:
        source = input_path
        if input_path.suffix.lower() != ".pdf":
            with stage("ocr:prepare_image"):
                source = prepare_image(input_path, folder / "_inputs" / f"{input_path.stem}.png", min_width)
        with stage("ocr:predict"):
            pages = list(engine.predict(str(source)))
        if not pages:
            raise ValueError("OCR returned no pages")
        for page, res in enumerate(pages, start=1):
            if ruled_tables:
                with stage("ocr:repair_tables"):
                    repair_tables(res, source)
            with stage("ocr:save"):
                res.save_to_json(save_path=str(folder))
                res.save_to_markdown(save_path=str(folder))
                res.save_to_html(save_path=str(folder))
                (folder / f"{input_path.stem}_page_{page:03d}_layout.json").write_text(
                    json.dumps(simplify_result(res), ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        status = "failed"
        print(f"Failed on {input_path.name}: {exc}", flush=True)
    (folder / "ocr_run.json").write_text(json.dumps({"status": status, "seconds": round(time.perf_counter() - started, 3)}),
                                         encoding="utf-8")
    return folder, status

# ---------- tables from visible borders ----------


def _boundaries(values, tolerance):
    """groups nearby coordinates and returns the mean of each group."""
    groups = []
    for value in sorted(values):
        if groups and value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [round(sum(group) / len(group)) for group in groups]


def _overlap(box, cell):
    x1, y1, x2, y2 = box
    a, b, c, d = cell
    return max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b)) / max(1, (x2-x1)*(y2-y1))


def detect_cells(image):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    height, width = gray.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(20, width // 40)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(20, height // 60), 1), np.uint8))
    borders = cv2.morphologyEx(horizontal | vertical, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(255 - borders)
    return [[int(x), int(y), int(x+w), int(y+h)] for x, y, w, h, area in stats[1:]
            if w >= 12 and h >= 8 and area / (w*h) > .8 and x > 0 and y > 0 and x+w < width and y+h < height]


def ruled_table(image, ocr, bbox, cells=None):
    """rebuilds the table from the visible grid; without reliable borders, returns None."""
    cells = [cell for cell in (detect_cells(image) if cells is None else cells) if _overlap(cell, bbox) > .9]
    if len(cells) < 8:
        return None
    eligible = [(i, text, box) for i, (text, box) in enumerate(zip(ocr.get("rec_texts", []), ocr.get("rec_boxes", [])))
                if text.strip() and _overlap(box, bbox) > .5]
    if not eligible:
        return None
    assigned, loose = [[] for _ in cells], []
    for i, text, box in eligible:
        hits = sorted([(_overlap(box, cell), j) for j, cell in enumerate(cells)], reverse=True)
        if hits[0][0] >= .55 and (len(hits) == 1 or hits[1][0] < .25):
            assigned[hits[0][1]].append((box[1], box[0], i, text))
        else:
            loose.append((box[1], i, text))
    matched = len(eligible) - len(loose)
    if matched / len(eligible) < .65:
        return None

    tolerance = max(3, round(image.shape[1] / 700))
    xs = _boundaries([v for c in cells for v in (c[0], c[2])], tolerance)
    ys = _boundaries([v for c in cells for v in (c[1], c[3])], tolerance)
    nearest = lambda value, edges: min(range(len(edges)), key=lambda i: abs(edges[i] - value))
    grid = [(nearest(c[0], xs), nearest(c[1], ys), nearest(c[2], xs), nearest(c[3], ys)) for c in cells]
    if any(left >= right or top >= bottom for left, top, right, bottom in grid):
        return None
    # horizontal bands that no cell crosses; neighboring bands with the same columns become one table
    cuts = [y for y in range(len(ys)) if not any(top < y < bottom for _, top, _, bottom in grid)]
    bands = []
    for lo, hi in zip(cuts, cuts[1:]):
        members = [i for i, (_, top, _, bottom) in enumerate(grid) if lo <= top < bottom <= hi]
        if not members:
            continue
        signature = tuple(sorted({v for i in members for v in (grid[i][0], grid[i][2])}))
        if bands and bands[-1]["end"] == lo and bands[-1]["signature"] == signature:
            bands[-1].update(end=hi, members=bands[-1]["members"] + members)
        else:
            bands.append({"start": lo, "end": hi, "signature": signature, "members": members})

    fragments = []
    for band in bands:
        members = band["members"]
        if not any(assigned[i] for i in members):
            continue
        columns = list(band["signature"])
        rows = sorted({v for i in members for v in (grid[i][1], grid[i][3])})
        html = ["<table><tbody>"]
        for top in rows[:-1]:
            html.append("<tr>")
            occupied = {x for i in members if grid[i][1] < top < grid[i][3]
                        for x in range(columns.index(grid[i][0]), columns.index(grid[i][2]))}
            starts = {columns.index(grid[i][0]): i for i in members if grid[i][1] == top}
            x = 0
            while x < len(columns)-1:
                if x in occupied or x not in starts:
                    html.append("" if x in occupied else "<td></td>")
                    x += 1
                    continue
                i = starts[x]
                left, _, right, bottom = grid[i]
                colspan, rowspan = columns.index(right) - columns.index(left), rows.index(bottom) - rows.index(top)
                attrs = (f' colspan="{colspan}"' if colspan > 1 else "") + (f' rowspan="{rowspan}"' if rowspan > 1 else "")
                html.append(f"<td{attrs}>{'<br>'.join(escape(line[3]) for line in sorted(assigned[i]))}</td>")
                x += colspan
            html.append("</tr>")
        html.append("</tbody></table>")
        fragments.append((ys[band["start"]], "".join(html)))
    fragments.extend((y, f"<p>{escape(text)}</p>") for y, _, text in loose)  # texts without a reliable position
    return {"html": "\n".join(fragment for _, fragment in sorted(fragments, key=lambda part: part[0])),
            "cells": cells, "matched_lines": matched, "loose_line_ids": [i for _, i, _ in loose]}


def repair_tables(res, input_path):
    blocks = [block for block in res["parsing_res_list"] if block.label == "table"]
    if not blocks:
        return
    import cv2

    preprocessed = res.get("doc_preprocessor_res", {})
    image = preprocessed.get("output_img")
    if image is None and not preprocessed.get("angle", 0):
        image = cv2.imread(str(input_path))
    if image is None:
        return
    cells = detect_cells(image)
    for block, table in zip(blocks, res["table_res_list"]):
        if repaired := ruled_table(image, res["overall_ocr_res"], block.bbox, cells):
            block.content = table["pred_html"] = repaired["html"]
            table["cell_box_list"] = repaired["cells"]

# ---------- html ----------

# for prompt versioning
BASE_PROMPT = load_prompt("base.txt")
MARKERS_PROMPT = load_prompt("markers.txt")
HTML_STYLE = load_prompt("style.txt")

def source_path(layout_path, kind):
    stem = layout_path.name.rsplit("_page_", 1)[0]
    return {"compact": layout_path, "markdown": layout_path.with_name(f"{stem}.md"),
            "full_json": layout_path.with_name(f"{stem}_res.json")}[kind]


def output_path(layout_path, kind, results_dir):
    intermediates_dir, html_dir = result_directories(results_dir)
    name = layout_path.name.removesuffix("_layout.json") + HTML_SUFFIX[kind]
    return (html_dir / layout_path.relative_to(intermediates_dir)).with_name(name)


def prepare_content(kind, path):
    content = path.read_text(encoding="utf-8")
    if kind == "markdown":
        return content
    data = json.loads(content)
    if kind == "full_json":
        data = [{"type": block.get("block_label"), "bbox": block.get("block_bbox"), "content": block.get("block_content")}
                for block in data.get("res", data).get("parsing_res_list", [])]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def clean_fragment(content, keep_classes=False):
    """removes styles and nested documents; keeps cells and merges."""
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup.find_all(["head", "style", "script", "meta", "link"]):
        tag.decompose()
    for tag in soup.find_all(["html", "body"]):
        tag.unwrap()
    allowed = {"rowspan", "colspan", "data-field", "data-section", "data-item", "data-index"}
    if keep_classes:
        allowed.add("class")
    for tag in soup.find_all(True):
        tag.attrs = {key: value for key, value in tag.attrs.items() if key in allowed}
    return soup


def render_source(kind, content):
    """html straight from the ocr, no llm."""
    fragments = [content] if kind == "markdown" else [
        str(block.get("content") or "") if block.get("type") == "table"
        else f"<p>{escape(str(block.get('content') or ''))}</p>" for block in json.loads(content)]
    soup = clean_fragment("\n".join(f"<section>{part}</section>" for part in fragments))
    for section in soup.find_all("section", recursive=False):
        section["class"] = "invoice-block"
    return add_presentation(soup)


def add_presentation(html):
    """applies the style without changing cell content."""
    soup = html if not isinstance(html, str) else clean_fragment(
        re.sub(r"^```(?:html)?\s*|\s*```$", "", html.strip(), flags=re.IGNORECASE), keep_classes=True)
    for cell in soup.find_all(["td", "th"]):
        if re.fullmatch(r"[+−-]?[\d.,%/ -]+", cell.get_text(strip=True)):
            cell["class"] = ["numeric"]
    for table in soup.find_all("table"):
        table.wrap(soup.new_tag("div", attrs={"class": "table-scroll", "tabindex": "0", "role": "region",
                                              "aria-label": "Tabela da nota fiscal"}))
    return ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Nota fiscal</title>{HTML_STYLE}</head><body>{soup}</body></html>')


@cache
def _client(engine="openrouter"):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(BASE_DIR / ".env")
    key = os.environ["OPENROUTER_API_KEY"] if engine == "openrouter" else "ollama"  # ollama ignores the key
    return OpenAI(base_url=LLM_URLS[engine], api_key=key, max_retries=5)


def _ask(engine, model, content, num_predict=16384, reasoning=False):
    """one chat call; content is text or a list of parts (text and image)."""
    response = _client(engine).chat.completions.create(
        model=model, temperature=0, max_tokens=num_predict, messages=[{"role": "user", "content": content}],
        # reasoning spends 5–16k tokens and truncates; ollama does not know the field
        extra_body={"reasoning": {"enabled": reasoning}} if engine == "openrouter" else None)
    record_llm(response.usage.prompt_tokens, response.usage.completion_tokens, getattr(response.usage, "cost", 0))
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("HTML truncated: increase num-predict.")
    if not choice.message.content:
        raise ValueError("The model returned no content.")
    return choice.message.content


def build_instructions(markers=True):
    return BASE_PROMPT + (MARKERS_PROMPT if markers else "") + "\n"


def build_prompt(kind, content, markers=True):
    source = ("Input: PaddleOCR Markdown with HTML tables." if kind == "markdown" else
              "Input: OCR JSON blocks. Use content as text/table markup, type as label, bbox for layout only; hide coordinates.")
    return f"{build_instructions(markers)}{source}\n\n{content}"


def ask_llm(kind, content, model=None, num_predict=16384, reasoning=False, engine="openrouter", prompt=None):
    return _ask(engine, model or MODELS[engine], prompt or build_prompt(kind, content), num_predict, reasoning)


def ask_vlm(image_path, model=None, num_predict=16384, engine="openrouter", markers=True):
    """html straight from the image, no ocr; the image is downscaled to VLM_MAX_SIDE and sent as png."""
    import base64
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unreadable image (the vlm does not accept pdf): {image_path}")
    if (scale := VLM_MAX_SIDE / max(image.shape[:2])) < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
    return _ask(engine, model or MODELS[engine], [
        {"type": "text", "text": f"{build_instructions(markers)}Input: image of a Brazilian invoice (DANFE). Transcribe every printed text exactly."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}], num_predict)


def write_html(layout_path, kind, results_dir, engine="direct", model=None, num_predict=16384, reasoning=False, markers=True):
    """writes a final html (engine direct, openrouter or ollama); the log goes in the intermediates."""
    source = source_path(layout_path, kind)
    if not source.is_file():
        print(f"Missing {kind} input: {source}")
        return None
    destination = output_path(layout_path, kind, results_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    #log = {"source": str(source), "engine": engine, "status": "failed"}
    log = {
        "source": str(source),
        "engine": engine,
        "prompt_version": PROMPT_VERSION if engine != "direct" else None,
        "status": "failed"
    }
    with stage(f"html:{engine}:{kind}") as record:
        try:
            content = prepare_content(kind, source)
            if engine == "direct":
                html = render_source(kind, content)
            else:
                raw = ask_llm(kind, content, model, num_predict, reasoning, engine,
                              prompt=build_prompt(kind, content, markers))
                html = add_presentation(raw)
                log["data_field_raw"] = raw.count("data-field=")
                log["data_field_final"] = html.count("data-field=")
            destination.write_text(html, encoding="utf-8")
            if engine != "direct":
                log.update(model=model or MODELS[engine], **{k: record[k] for k in ("tokens_in", "tokens_out", "cost_usd")})
            log["status"] = "accepted"
            print(f"HTML ({kind}): {destination}", flush=True)
        except Exception as exc:
            log["error"] = str(exc)
            print(f"{kind} flow failed for {source.name}: {exc}", flush=True)
    log["duration_seconds"] = round(record["seconds"], 3)
    layout_path.with_name(destination.name).with_suffix(".generation.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    return log
