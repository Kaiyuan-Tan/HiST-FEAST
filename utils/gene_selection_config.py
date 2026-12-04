"""Load shared gene selection settings and assemble the saved protocol metadata."""
import json

from utils.paths import ROOT

with (ROOT / "config" / "gene_selection.json").open(encoding="utf-8") as _file:
    _config = json.load(_file)

CONTROL_PREFIXES = tuple(_config["CONTROL_PREFIXES"])
HMHVG_EXCLUDED_PREFIXES = tuple(_config["HMHVG_EXCLUDED_PREFIXES"])
GENE_SELECTION_PROTOCOLS = _config["GENE_SELECTION_PROTOCOLS"]
GENE_SELECTION_PROTOCOL = GENE_SELECTION_PROTOCOLS["hmhvg"]

# Build the recorded exclusions from the same prefixes used for selection.
GENE_SELECTION_PROTOCOL["excluded_prefixes"] = list(CONTROL_PREFIXES + HMHVG_EXCLUDED_PREFIXES)
GENE_SELECTION_PROTOCOLS["hvg"]["excluded_prefixes"] = list(CONTROL_PREFIXES)
