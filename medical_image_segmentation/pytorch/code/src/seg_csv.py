"""Typed, flat CSV fields for segmentation protocols, fits and scalar evidence."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


def _rows(value, path=""):
    if isinstance(value, (dict, list, tuple)):
        mapping = isinstance(value, dict)
        yield path, "mapping" if mapping else "list", ""
        for key, item in (value.items() if mapping else enumerate(value)):
            field = str(key).replace("~", "~0").replace("/", "~1")
            yield from _rows(item, path + "/" + field)
    else:
        if hasattr(value, "item"):
            value = value.item()
        if value is None:
            yield path, "null", ""
        elif isinstance(value, bool):
            yield path, "bool", int(value)
        elif isinstance(value, (int, float, str)):
            yield path, type(value).__name__, value
        else:
            raise TypeError(f"Unsupported metadata at {path}: {type(value)}")


def write_metadata(path, value):
    """Replace a complete CSV only after all nested fields have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                           newline="", delete=False, suffix=".tmp") as stream:
        pending = Path(stream.name)
        try:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("field", "type", "value"))
            writer.writerows(_rows(value))
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_metadata(path):
    """Rebuild ordered records without guessing numeric IDs or evaluating code."""
    nodes = {}
    parsers = {"str": str, "int": int, "float": float, "null": lambda _: None,
               "bool": {"0": False, "1": True}.__getitem__,
               "mapping": lambda _: {}, "list": lambda _: []}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["field", "type", "value"]:
            raise ValueError(f"Invalid metadata header: {path}")
        for field, kind, raw in rows:
            if field in nodes or kind not in parsers:
                raise ValueError(f"Invalid metadata field: {field}")
            value = parsers[kind](raw)
            if field:
                prefix, _, key = field.rpartition("/")
                parent = nodes.get(prefix)
                if isinstance(parent, list) and key == str(len(parent)):
                    parent.append(value)
                elif isinstance(parent, dict):
                    parent[key.replace("~1", "/").replace("~0", "~")] = value
                else:
                    raise ValueError(f"Missing or invalid parent for {field}")
            nodes[field] = value
    if "" not in nodes:
        raise ValueError(f"Missing metadata root: {path}")
    return nodes[""]


def start_protocol(output_dir, protocol):
    """Retain completed methods only for an unchanged protocol."""
    path = Path(output_dir) / "01_configuration.csv"
    if not path.exists() or read_metadata(path)["protocol"] != protocol:
        write_metadata(path, dict(protocol=protocol, methods={}))
