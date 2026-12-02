"""
iSEA - Dataset balance diagnostic (single-file module)

Quantifies and flags the uneven distribution of instances among taxa BEFORE training,
helping the user decide whether to remove rare taxa (whose presence in the validation
set may lower the mAP) or to expand the sampling of underrepresented organisms.

Usage in video_annotator.py:
    from .balance_diagnostic import BalanceDiagnosticDialog

    dlg = BalanceDiagnosticDialog(yaml_path, self.language, self)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        dataset_dir = dlg.dataset_dir      # original dir, or the filtered copy

Headless usage (no GUI needed):
    counts = count_dataset("dataset.yaml")
    report = diagnose(counts, Thresholds())
    export_report(report, "balance.csv")
    new_yaml = create_filtered_dataset("dataset.yaml", {3, 7}, "dataset_filtered")
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set

import yaml

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressDialog, QPushButton,
    QSpinBox, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout
)

from .utils import style_progress_dialog


# =============================================================================
# PART 1 - LOGIC (no Qt usage below this line until PART 2)
# =============================================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")

# Flag codes (translated in the UI layer)
F_EMPTY = "empty"                  # no instance in any split
F_NO_TRAIN = "no_train"            # present in val but never seen in training -> AP = 0
F_CRITICAL_RARE = "critical_rare"  # train instances < critical_min
F_RARE = "rare"                    # train instances < rare_min
F_NO_VAL = "no_val"                # trained but never evaluated
F_LOW_VAL = "low_val"              # too few val instances for a stable AP
F_DOMINANT = "dominant"            # far above the median class

SEV_OK, SEV_WARNING, SEV_CRITICAL = "ok", "warning", "critical"
ACT_KEEP, ACT_EXPAND, ACT_REMOVE, ACT_REVIEW_SPLIT, ACT_REDUCE = (
    "keep", "expand", "remove", "review_split", "reduce")


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Thresholds:
    critical_min: int = 10      # below this many train instances: remove/merge
    rare_min: int = 50          # below this: expand sampling
    low_val: int = 5            # below this many val instances: AP is unreliable
    dominant_ratio: float = 10  # x times the median train count
    target: int = 100           # instances per class used to compute the deficit


@dataclass
class DatasetCounts:
    yaml_path: str
    names: Dict[int, str]
    inst: Dict[str, Counter] = field(default_factory=dict)   # split -> class_id -> instances
    imgs: Dict[str, Counter] = field(default_factory=dict)   # split -> class_id -> images
    n_images: Dict[str, int] = field(default_factory=dict)
    n_background: Dict[str, int] = field(default_factory=dict)  # images without labels
    unknown_ids: Set[int] = field(default_factory=set)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ClassStats:
    class_id: int
    name: str
    train_inst: int = 0
    val_inst: int = 0
    train_imgs: int = 0
    val_imgs: int = 0
    share_pct: float = 0.0            # share of all train instances
    flags: List[str] = field(default_factory=list)
    severity: str = SEV_OK
    action: str = ACT_KEEP
    deficit: int = 0                  # instances missing to reach Thresholds.target


@dataclass
class BalanceReport:
    classes: List[ClassStats]
    n_classes: int
    total_train_inst: int
    total_val_inst: int
    gini: float
    evenness: float                   # Pielou's J on train instances, 0..1
    effective_classes: float          # exp(Shannon entropy)
    imbalance_ratio: float            # max / min (non-zero) train instances
    median_train: float
    severity: str                     # balanced | moderate | severe
    n_critical: int
    n_warning: int
    unreliable_val_classes: int       # classes whose val AP is statistically unreliable
    notes: List[str]
    thresholds: Thresholds


# =============================================================================
# COUNTING
# =============================================================================

def _parse_names(raw) -> Dict[int, str]:
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    return {}


def _image_to_label(img: Path) -> Path:
    """Same rule Ultralytics uses: last '/images/' becomes '/labels/'."""
    s = str(img)
    a, b = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    i = s.rfind(a)
    if i >= 0:
        s = s[:i] + b + s[i + len(a):]
    return Path(s).with_suffix(".txt")


def _resolve_split_images(root: Path, entry) -> List[Path]:
    """Resolve a yaml split entry (dir, .txt list, file or list of those) to image paths."""
    if entry is None:
        return []
    entries = entry if isinstance(entry, (list, tuple)) else [entry]
    images: List[Path] = []
    for item in entries:
        p = Path(str(item))
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            images.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS))
        elif p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                lp = Path(line)
                if line.startswith("./"):
                    lp = p.parent / line[2:]
                elif not lp.is_absolute():
                    lp = root / lp
                images.append(lp)
        elif p.is_file():
            images.append(p)
    return images


def _read_label_ids(label_path: Path) -> List[int]:
    ids = []
    try:
        with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5:          # bbox (5) or polygon (>=7) both start with class id
                    try:
                        ids.append(int(float(parts[0])))
                    except ValueError:
                        continue
    except OSError:
        pass
    return ids


def load_dataset_yaml(yaml_path: str):
    yaml_path = Path(yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    root = Path(str(data.get("path", yaml_path.parent)))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    return data, root


def count_dataset(yaml_path: str,
                  progress: Optional[Callable[[int, int], bool]] = None) -> DatasetCounts:
    """Count instances and images per class and per split.

    `progress(i, total)` may return False to abort (the partial result is returned).
    """
    data, root = load_dataset_yaml(yaml_path)
    counts = DatasetCounts(yaml_path=str(yaml_path), names=_parse_names(data.get("names")))

    split_images = {s: _resolve_split_images(root, data.get(s)) for s in SPLITS if data.get(s)}
    total = sum(len(v) for v in split_images.values())
    done = 0

    for split, images in split_images.items():
        inst, imgs = Counter(), Counter()
        background = 0
        for img in images:
            ids = _read_label_ids(_image_to_label(img))
            if not ids:
                background += 1
            inst.update(ids)
            imgs.update(set(ids))
            done += 1
            if progress and done % 50 == 0 and progress(done, total) is False:
                break
        counts.inst[split], counts.imgs[split] = inst, imgs
        counts.n_images[split] = len(images)
        counts.n_background[split] = background
        counts.unknown_ids |= {c for c in inst if c not in counts.names}

    if "train" not in counts.inst or counts.n_images.get("train", 0) == 0:
        counts.warnings.append("no_train_images")
    if "val" not in counts.inst or counts.n_images.get("val", 0) == 0:
        counts.warnings.append("no_val_images")
    if counts.unknown_ids:
        counts.warnings.append("unknown_ids")
    return counts


# =============================================================================
# DIAGNOSIS
# =============================================================================

def gini(values: Iterable[float]) -> float:
    x = sorted(float(v) for v in values)
    n, s = len(x), sum(x)
    if n == 0 or s == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(x))
    return (2 * weighted) / (n * s) - (n + 1) / n


def _median(values: List[float]) -> float:
    v = sorted(values)
    if not v:
        return 0.0
    m = len(v) // 2
    return float(v[m]) if len(v) % 2 else (v[m - 1] + v[m]) / 2


def diagnose(counts: DatasetCounts, thr: Optional[Thresholds] = None) -> BalanceReport:
    thr = thr or Thresholds()
    train, val = counts.inst.get("train", Counter()), counts.inst.get("val", Counter())
    train_i, val_i = counts.imgs.get("train", Counter()), counts.imgs.get("val", Counter())

    class_ids = sorted(set(counts.names) | set(train) | set(val))
    total_train = sum(train.values())
    nonzero = [train[c] for c in class_ids if train[c] > 0]
    median_nz = _median(nonzero)

    stats: List[ClassStats] = []
    for cid in class_ids:
        cs = ClassStats(
            class_id=cid, name=counts.names.get(cid, f"id_{cid}"),
            train_inst=train[cid], val_inst=val[cid],
            train_imgs=train_i[cid], val_imgs=val_i[cid],
            share_pct=100.0 * train[cid] / total_train if total_train else 0.0)

        if cs.train_inst == 0 and cs.val_inst == 0:
            cs.flags.append(F_EMPTY)
        elif cs.train_inst == 0:
            cs.flags.append(F_NO_TRAIN)
        elif cs.train_inst < thr.critical_min:
            cs.flags.append(F_CRITICAL_RARE)
        elif cs.train_inst < thr.rare_min:
            cs.flags.append(F_RARE)

        if cs.train_inst > 0:
            if cs.val_inst == 0:
                cs.flags.append(F_NO_VAL)
            elif cs.val_inst < thr.low_val:
                cs.flags.append(F_LOW_VAL)
        if median_nz and cs.train_inst > thr.dominant_ratio * median_nz:
            cs.flags.append(F_DOMINANT)

        if any(f in cs.flags for f in (F_EMPTY, F_NO_TRAIN, F_CRITICAL_RARE)):
            cs.severity, cs.action = SEV_CRITICAL, ACT_REMOVE
        elif F_RARE in cs.flags:
            cs.severity, cs.action = SEV_WARNING, ACT_EXPAND
        elif F_NO_VAL in cs.flags or F_LOW_VAL in cs.flags:
            cs.severity, cs.action = SEV_WARNING, ACT_REVIEW_SPLIT
        elif F_DOMINANT in cs.flags:
            cs.severity, cs.action = SEV_WARNING, ACT_REDUCE

        if cs.action in (ACT_REMOVE, ACT_EXPAND) and cs.train_inst > 0:
            cs.deficit = max(0, thr.target - cs.train_inst)
        stats.append(cs)

    # --- global metrics (on train instances: this is what the model learns from) ---
    k = len(class_ids)
    probs = [c / total_train for c in nonzero] if total_train else []
    entropy = -sum(p * math.log(p) for p in probs)
    evenness = entropy / math.log(k) if k > 1 else 1.0
    imbalance = (max(nonzero) / min(nonzero)) if nonzero else 0.0
    n_crit = sum(c.severity == SEV_CRITICAL for c in stats)
    n_warn = sum(c.severity == SEV_WARNING for c in stats)
    unreliable = sum(1 for c in stats
                     if c.train_inst > 0 and c.val_inst < thr.low_val and F_NO_VAL not in c.flags
                     ) + sum(1 for c in stats if F_NO_VAL in c.flags)

    if n_crit or evenness < 0.4 or imbalance > 100:
        severity = "severe"
    elif n_warn or evenness < 0.7 or imbalance > 20:
        severity = "moderate"
    else:
        severity = "balanced"

    notes: List[str] = []
    if k:
        notes.append(f"val_weight:{unreliable}:{k}")
    for w in counts.warnings:
        notes.append(f"warn:{w}")

    return BalanceReport(
        classes=stats, n_classes=k,
        total_train_inst=total_train, total_val_inst=sum(val.values()),
        gini=gini([train[c] for c in class_ids]), evenness=evenness,
        effective_classes=math.exp(entropy) if probs else 0.0,
        imbalance_ratio=imbalance, median_train=median_nz, severity=severity,
        n_critical=n_crit, n_warning=n_warn, unreliable_val_classes=unreliable,
        notes=notes, thresholds=thr)


def removal_impact(report: BalanceReport, drop_ids: Set[int]) -> Dict[str, float]:
    """What would be lost by excluding `drop_ids` from the dataset."""
    dropped = [c for c in report.classes if c.class_id in drop_ids]
    tr = sum(c.train_inst for c in dropped)
    va = sum(c.val_inst for c in dropped)
    return {
        "classes": len(dropped),
        "train_inst": tr,
        "val_inst": va,
        "train_pct": 100.0 * tr / report.total_train_inst if report.total_train_inst else 0.0,
        "val_pct": 100.0 * va / report.total_val_inst if report.total_val_inst else 0.0,
    }


# =============================================================================
# EXPORT
# =============================================================================

def export_report(report: BalanceReport, path: str) -> None:
    """Write the report as .csv (per-class table) or .json (table + global metrics)."""
    path = str(path)
    rows = [{
        "class_id": c.class_id, "name": c.name,
        "train_instances": c.train_inst, "val_instances": c.val_inst,
        "train_images": c.train_imgs, "val_images": c.val_imgs,
        "train_share_pct": round(c.share_pct, 3),
        "severity": c.severity, "flags": ";".join(c.flags),
        "suggested_action": c.action, "deficit_to_target": c.deficit,
    } for c in report.classes]

    if path.lower().endswith(".json"):
        t = report.thresholds
        payload = {
            "global": {
                "n_classes": report.n_classes,
                "total_train_instances": report.total_train_inst,
                "total_val_instances": report.total_val_inst,
                "gini": round(report.gini, 4),
                "evenness_pielou": round(report.evenness, 4),
                "effective_classes": round(report.effective_classes, 2),
                "imbalance_ratio": round(report.imbalance_ratio, 2),
                "median_train_instances": report.median_train,
                "severity": report.severity,
                "classes_with_unreliable_val_ap": report.unreliable_val_classes,
            },
            "thresholds": vars(t), "classes": rows,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    else:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["class_id"])
            w.writeheader()
            w.writerows(rows)


# =============================================================================
# FILTERED DATASET
# =============================================================================

def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)           # no extra disk usage when on the same volume
    except OSError:
        shutil.copy2(src, dst)


def create_filtered_dataset(yaml_path: str, drop_ids: Set[int], out_dir: str,
                            progress: Optional[Callable[[int, int], bool]] = None) -> str:
    """Create a copy of the dataset without the classes in `drop_ids`.

    - Remaining class ids are renumbered contiguously (0..N-1).
    - Images whose objects were ALL removed are skipped: keeping them would teach the
      model that the removed organisms are background.
    - Images that were already background (no label file / empty) are kept.
    - Works for detection and segmentation labels (only the first token is rewritten).
    Returns the path of the new dataset.yaml.
    """
    data, root = load_dataset_yaml(yaml_path)
    names = _parse_names(data.get("names"))
    kept = [cid for cid in sorted(names) if cid not in drop_ids]
    remap = {old: new for new, old in enumerate(kept)}

    out = Path(out_dir)
    split_images = {s: _resolve_split_images(root, data.get(s)) for s in SPLITS if data.get(s)}
    total = sum(len(v) for v in split_images.values())
    done = 0
    new_cfg = {"path": str(out.absolute()).replace("\\", "/") + "/",
               "nc": len(kept), "names": {remap[c]: names[c] for c in kept}}

    for split, images in split_images.items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        used: Set[str] = set()
        for img in images:
            done += 1
            if progress and progress(done, total) is False:
                raise InterruptedError("cancelled")
            lbl = _image_to_label(img)
            new_lines, had_labels = [], False
            if lbl.exists():
                for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    had_labels = True
                    try:
                        cid = int(float(parts[0]))
                    except ValueError:
                        continue
                    if cid in remap:
                        new_lines.append(" ".join([str(remap[cid])] + parts[1:]))
            if had_labels and not new_lines:
                continue                              # only removed taxa in this image
            stem, n = img.stem, 1
            while f"{stem}{img.suffix}" in used:      # avoid name collisions across folders
                stem, n = f"{img.stem}_{n}", n + 1
            used.add(f"{stem}{img.suffix}")
            _link_or_copy(img, img_dir / f"{stem}{img.suffix}")
            if new_lines:
                (lbl_dir / f"{stem}.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        new_cfg[split] = f"images/{split}"

    new_yaml = out / "dataset.yaml"
    with open(new_yaml, "w", encoding="utf-8") as f:
        yaml.dump(new_cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    return str(new_yaml)


# =============================================================================
# PART 2 - QT DIALOG
# =============================================================================

# -----------------------------------------------------------------------------
# Texts (self-contained; move to translations.py if you prefer)
# -----------------------------------------------------------------------------
_T = {
    "en": {
        "title": "Dataset balance diagnostic",
        "thresholds": "Thresholds",
        "critical_min": "Critical (train instances <)",
        "rare_min": "Rare (train instances <)",
        "low_val": "Low validation (val instances <)",
        "cols": ["Exclude", "Taxon", "Train inst.", "Val inst.", "Train imgs", "Val imgs",
                 "Train distribution (log)", "Diagnosis", "Suggestion"],
        "summary": ("<b>{n}</b> taxa · <b>{tr}</b> train / <b>{va}</b> val instances · "
                    "Gini <b>{gini:.2f}</b> · evenness <b>{ev:.2f}</b> · "
                    "effective taxa <b>{neff:.1f}</b> · max/min <b>{ir:.0f}×</b>"),
        "sev": {"balanced": "BALANCED", "moderate": "MODERATE IMBALANCE", "severe": "SEVERE IMBALANCE"},
        "counts": "{c} critical · {w} warnings",
        "val_weight": ("{u} of {k} taxa have too few validation instances for a stable AP. "
                       "Each taxon weighs 1/{k} in the mAP, so these noisy values can move "
                       "the overall mAP."),
        "warn_no_train_images": "No training images were found.",
        "warn_no_val_images": "No validation images were found: mAP cannot be computed.",
        "warn_unknown_ids": "Label files contain class ids missing from dataset.yaml.",
        "flags": {"empty": "no instances", "no_train": "absent from train (AP=0)",
                  "critical_rare": "critically rare", "rare": "rare",
                  "no_val": "absent from val", "low_val": "few val instances",
                  "dominant": "dominant"},
        "actions": {"keep": "OK", "expand": "Expand sampling (+{d})",
                    "remove": "Remove or merge into a higher rank",
                    "review_split": "Rebalance train/val split",
                    "reduce": "Subsample / add other taxa"},
        "expand_noval": "Expand sampling",
        "select_suggested": "Select taxa suggested for removal",
        "clear": "Clear selection",
        "impact": "Excluding {c} taxa removes {t} train instances ({tp:.1f}%) and {v} val instances ({vp:.1f}%).",
        "impact_none": "No taxa selected for exclusion.",
        "export": "Export report…",
        "filter": "Create filtered dataset…",
        "train": "Continue to training",
        "cancel": "Cancel",
        "scanning": "Scanning labels…",
        "choose_out": "Folder for the filtered dataset",
        "filter_done": ("Filtered dataset created:\n{p}\n\nThe diagnostic was recomputed on it and "
                        "training will use this copy. The original is untouched."),
        "filter_err": "Could not create the filtered dataset:\n{e}",
        "nothing": "Select at least one taxon to exclude.",
        "all_removed": "You cannot exclude every taxon.",
        "export_filter": "CSV (*.csv);;JSON (*.json)",
        "load_err": "Could not analyse the dataset:\n{e}",
        "warn": "Warning",
    },
    "pt": {
        "title": "Diagnóstico de balanceamento do dataset",
        "thresholds": "Limiares",
        "critical_min": "Crítico (instâncias de treino <)",
        "rare_min": "Raro (instâncias de treino <)",
        "low_val": "Validação baixa (instâncias de val <)",
        "cols": ["Excluir", "Táxon", "Inst. treino", "Inst. val", "Imgs treino", "Imgs val",
                 "Distribuição no treino (log)", "Diagnóstico", "Sugestão"],
        "summary": ("<b>{n}</b> táxons · <b>{tr}</b> instâncias de treino / <b>{va}</b> de val · "
                    "Gini <b>{gini:.2f}</b> · equitabilidade <b>{ev:.2f}</b> · "
                    "táxons efetivos <b>{neff:.1f}</b> · máx/mín <b>{ir:.0f}×</b>"),
        "sev": {"balanced": "BALANCEADO", "moderate": "DESBALANCEAMENTO MODERADO",
                "severe": "DESBALANCEAMENTO SEVERO"},
        "counts": "{c} críticos · {w} alertas",
        "val_weight": ("{u} de {k} táxons têm poucas instâncias na validação para um AP estável. "
                       "Cada táxon pesa 1/{k} no mAP, então esses valores ruidosos podem "
                       "deslocar o mAP geral."),
        "warn_no_train_images": "Nenhuma imagem de treino encontrada.",
        "warn_no_val_images": "Nenhuma imagem de validação encontrada: o mAP não pode ser calculado.",
        "warn_unknown_ids": "Há labels com IDs de classe ausentes no dataset.yaml.",
        "flags": {"empty": "sem instâncias", "no_train": "ausente no treino (AP=0)",
                  "critical_rare": "criticamente raro", "rare": "raro",
                  "no_val": "ausente na validação", "low_val": "poucas inst. na val",
                  "dominant": "dominante"},
        "actions": {"keep": "OK", "expand": "Ampliar amostragem (+{d})",
                    "remove": "Remover ou agrupar em rank superior",
                    "review_split": "Rebalancear divisão treino/val",
                    "reduce": "Subamostrar / adicionar outros táxons"},
        "expand_noval": "Ampliar amostragem",
        "select_suggested": "Selecionar táxons sugeridos para remoção",
        "clear": "Limpar seleção",
        "impact": "Excluir {c} táxons remove {t} instâncias de treino ({tp:.1f}%) e {v} de validação ({vp:.1f}%).",
        "impact_none": "Nenhum táxon selecionado para exclusão.",
        "export": "Exportar relatório…",
        "filter": "Criar dataset filtrado…",
        "train": "Continuar para o treino",
        "cancel": "Cancelar",
        "scanning": "Lendo labels…",
        "choose_out": "Pasta do dataset filtrado",
        "filter_done": ("Dataset filtrado criado:\n{p}\n\nO diagnóstico foi recalculado nele e o "
                        "treino usará esta cópia. O original não foi alterado."),
        "filter_err": "Não foi possível criar o dataset filtrado:\n{e}",
        "nothing": "Selecione ao menos um táxon para excluir.",
        "all_removed": "Não é possível excluir todos os táxons.",
        "export_filter": "CSV (*.csv);;JSON (*.json)",
        "load_err": "Não foi possível analisar o dataset:\n{e}",
        "warn": "Aviso",
    },
}

_SEV_BG = {SEV_CRITICAL: QColor(255, 205, 205), SEV_WARNING: QColor(255, 236, 179)}
_SEV_BAR = {SEV_CRITICAL: "#e53935", SEV_WARNING: "#fb8c00"}
BAR_ROLE = Qt.ItemDataRole.UserRole + 1
_SEV_BADGE = {"severe": "#e53935", "moderate": "#fb8c00", "balanced": "#43a047"}


class _NumItem(QTableWidgetItem):
    """Table item that sorts numerically."""

    def __init__(self, value):
        super().__init__(str(value))
        self.setData(Qt.ItemDataRole.UserRole, value)
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        return self.data(Qt.ItemDataRole.UserRole) < other.data(Qt.ItemDataRole.UserRole)


class _BarDelegate(QStyledItemDelegate):
    """Draws a horizontal bar from item data (stays aligned when the table is sorted)."""

    def paint(self, painter, option, index):
        data = index.data(BAR_ROLE)
        if not data:
            return super().paint(painter, option, index)
        frac, text, color = data
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect).adjusted(3, 4, -3, -4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(128, 128, 128, 45))
        painter.drawRoundedRect(r, 3, 3)
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(QRectF(r.left(), r.top(), max(2.0, r.width() * frac), r.height()), 3, 3)
        painter.setPen(option.palette.text().color())
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class BalanceDiagnosticDialog(QDialog):
    COL_EXCL, COL_NAME, COL_TR, COL_VA, COL_TRI, COL_VAI, COL_BAR, COL_FLAGS, COL_ACT = range(9)

    def __init__(self, yaml_path, language="en", parent=None):
        super().__init__(parent)
        self.t = _T.get(language, _T["en"])
        self.yaml_path = str(yaml_path)
        self.dataset_dir = str(Path(yaml_path).parent)
        self.counts = None
        self.report = None
        self.setWindowTitle(self.t["title"])
        self.resize(1050, 640)
        self._build_ui()
        self._scan()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        t = self.t
        root = QVBoxLayout(self)

        self.badge = QLabel()
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.badge)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        root.addWidget(self.notes)

        box = QGroupBox(t["thresholds"])
        form = QHBoxLayout(box)
        self.sp_crit = self._spin(1, 10_000, 10)
        self.sp_rare = self._spin(1, 100_000, 50)
        self.sp_lowval = self._spin(1, 1_000, 5)
        for label, sp in ((t["critical_min"], self.sp_crit), (t["rare_min"], self.sp_rare),
                          (t["low_val"], self.sp_lowval)):
            f = QFormLayout()
            f.addRow(label, sp)
            form.addLayout(f)
        root.addWidget(box)

        self.table = QTableWidget(0, len(t["cols"]))
        self.table.setHorizontalHeaderLabels(t["cols"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(self.COL_BAR, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(self.COL_FLAGS, QHeaderView.ResizeMode.Stretch)
        self.table.setItemDelegateForColumn(self.COL_BAR, _BarDelegate(self.table))
        self.table.itemChanged.connect(self._update_impact)
        root.addWidget(self.table, 1)

        self.impact = QLabel()
        root.addWidget(self.impact)

        row = QHBoxLayout()
        b_sel = QPushButton(t["select_suggested"])
        b_clr = QPushButton(t["clear"])
        b_exp = QPushButton(t["export"])
        self.b_filter = QPushButton(t["filter"])
        b_sel.clicked.connect(self._select_suggested)
        b_clr.clicked.connect(lambda: self._set_checked(set()))
        b_exp.clicked.connect(self._export)
        self.b_filter.clicked.connect(self._make_filtered)
        for b in (b_sel, b_clr, b_exp, self.b_filter):
            row.addWidget(b)
        row.addStretch(1)
        b_go = QPushButton(t["train"])
        b_go.setDefault(True)
        b_cancel = QPushButton(t["cancel"])
        b_go.clicked.connect(self.accept)
        b_cancel.clicked.connect(self.reject)
        row.addWidget(b_cancel)
        row.addWidget(b_go)
        root.addLayout(row)

        for sp in (self.sp_crit, self.sp_rare, self.sp_lowval):
            sp.valueChanged.connect(self._refresh)

    @staticmethod
    def _spin(lo, hi, val):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    # ------------------------------------------------------------ analysis
    def _thresholds(self):
        crit = min(self.sp_crit.value(), self.sp_rare.value())
        return Thresholds(critical_min=crit, rare_min=self.sp_rare.value(),
                          low_val=self.sp_lowval.value())

    def _scan(self):
        """Slow step: read label files once."""
        progress = QProgressDialog(self.t["scanning"], None, 0, 0, self)
        style_progress_dialog(progress)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)

        def cb(done, total):
            progress.setMaximum(total)
            progress.setValue(done)
            QApplication.processEvents()
            return True

        try:
            self.counts = count_dataset(self.yaml_path, cb)
        except Exception as e:
            progress.close()
            QMessageBox.critical(self, self.t["title"], self.t["load_err"].format(e=e))
            self.counts = None
            return
        progress.close()
        self._refresh()

    def _refresh(self, *_):
        """Fast step: recompute flags from cached counts."""
        if self.counts is None:
            return
        keep = self._checked_ids()
        self.report = diagnose(self.counts, self._thresholds())
        self._fill_table(keep)
        self._fill_header()
        self._update_impact()

    # --------------------------------------------------------------- render
    def _fill_header(self):
        r, t = self.report, self.t
        self.badge.setText(f"{t['sev'][r.severity]}   —   "
                           f"{t['counts'].format(c=r.n_critical, w=r.n_warning)}")
        self.badge.setStyleSheet(
            f"background:{_SEV_BADGE[r.severity]};color:white;font-weight:bold;"
            "padding:6px;border-radius:4px;")
        self.summary.setText(t["summary"].format(
            n=r.n_classes, tr=r.total_train_inst, va=r.total_val_inst, gini=r.gini,
            ev=r.evenness, neff=r.effective_classes, ir=r.imbalance_ratio))
        msgs = []
        for note in r.notes:
            if note.startswith("val_weight:") and r.unreliable_val_classes:
                _, u, k = note.split(":")
                msgs.append(t["val_weight"].format(u=u, k=k))
            elif note.startswith("warn:"):
                msgs.append(t.get("warn_" + note[5:], note[5:]))
        self.notes.setText("\n".join(msgs))
        self.notes.setVisible(bool(msgs))

    def _fill_table(self, keep_checked):
        t, r = self.t, self.report
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(r.classes))
        max_tr = max((c.train_inst for c in r.classes), default=1) or 1

        for row, c in enumerate(r.classes):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked if c.class_id in keep_checked
                              else Qt.CheckState.Unchecked)
            chk.setData(Qt.ItemDataRole.UserRole, c.class_id)
            self.table.setItem(row, self.COL_EXCL, chk)
            self.table.setItem(row, self.COL_NAME, QTableWidgetItem(c.name))
            self.table.setItem(row, self.COL_TR, _NumItem(c.train_inst))
            self.table.setItem(row, self.COL_VA, _NumItem(c.val_inst))
            self.table.setItem(row, self.COL_TRI, _NumItem(c.train_imgs))
            self.table.setItem(row, self.COL_VAI, _NumItem(c.val_imgs))

            bar = _NumItem(c.train_inst)
            bar.setText("")
            bar.setData(BAR_ROLE, (math.log1p(c.train_inst) / math.log1p(max_tr),
                                   f"{c.train_inst}  ({c.share_pct:.1f}%)",
                                   _SEV_BAR.get(c.severity, "#1e88e5")))
            self.table.setItem(row, self.COL_BAR, bar)

            self.table.setItem(row, self.COL_FLAGS, QTableWidgetItem(
                ", ".join(t["flags"][f] for f in c.flags)))
            self.table.setItem(row, self.COL_ACT, QTableWidgetItem(self._action_text(c)))

            if c.severity in _SEV_BG:
                for col in (self.COL_EXCL, self.COL_NAME, self.COL_TR, self.COL_VA,
                            self.COL_TRI, self.COL_VAI, self.COL_FLAGS, self.COL_ACT):
                    it = self.table.item(row, col)
                    it.setBackground(_SEV_BG[c.severity])
                    it.setForeground(QColor(0, 0, 0))

        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)

    def _action_text(self, c):
        a = self.t["actions"]
        if c.action == ACT_EXPAND:
            return a["expand"].format(d=c.deficit)
        return a.get(c.action, "")

    # ------------------------------------------------------------ selection
    def _checked_ids(self):
        ids = set()
        for row in range(self.table.rowCount()):
            it = self.table.item(row, self.COL_EXCL)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                ids.add(it.data(Qt.ItemDataRole.UserRole))
        return ids

    def _set_checked(self, ids):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            it = self.table.item(row, self.COL_EXCL)
            cid = it.data(Qt.ItemDataRole.UserRole)
            it.setCheckState(Qt.CheckState.Checked if cid in ids else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        self._update_impact()

    def _select_suggested(self):
        self._set_checked({c.class_id for c in self.report.classes if c.action == ACT_REMOVE})

    def _update_impact(self, *_):
        ids = self._checked_ids()
        if not ids or self.report is None:
            self.impact.setText(self.t["impact_none"])
            return
        i = removal_impact(self.report, ids)
        self.impact.setText(self.t["impact"].format(
            c=i["classes"], t=i["train_inst"], tp=i["train_pct"],
            v=i["val_inst"], vp=i["val_pct"]))

    # -------------------------------------------------------------- actions
    def _export(self):
        if self.report is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self.t["export"], "balance_report.csv", self.t["export_filter"])
        if path:
            export_report(self.report, path)

    def _make_filtered(self):
        ids = self._checked_ids()
        if not ids:
            QMessageBox.information(self, self.t["title"], self.t["nothing"])
            return
        if len(ids) >= self.report.n_classes:
            QMessageBox.warning(self, self.t["warn"], self.t["all_removed"])
            return
        base = QFileDialog.getExistingDirectory(self, self.t["choose_out"],
                                                str(Path(self.dataset_dir).parent))
        if not base:
            return
        out = Path(base) / f"{Path(self.dataset_dir).name}_filtered"

        progress = QProgressDialog(self.t["scanning"], self.t["cancel"], 0, 100, self)
        style_progress_dialog(progress)
        progress.setWindowModality(Qt.WindowModality.WindowModal)

        def cb(done, total):
            progress.setMaximum(total)
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            new_yaml = create_filtered_dataset(self.yaml_path, ids, str(out), cb)
        except InterruptedError:
            progress.close()
            return
        except Exception as e:
            progress.close()
            QMessageBox.critical(self, self.t["title"], self.t["filter_err"].format(e=e))
            return
        progress.close()

        self.yaml_path = new_yaml
        self.dataset_dir = str(Path(new_yaml).parent)
        self.counts = count_dataset(new_yaml)
        self._refresh()
        self._set_checked(set())
        QMessageBox.information(self, self.t["title"], self.t["filter_done"].format(p=out))