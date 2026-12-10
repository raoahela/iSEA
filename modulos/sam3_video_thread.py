"""
iSEA - SAM 3 video thread

Propaga um conceito (texto ou caixas-exemplo) por um trecho do vídeo.

Motores:
  * "meta"        -> biblioteca oficial `sam3` (facebookresearch/sam3):
                     start_session / add_prompt / propagate_in_video / close_session.
                     Só prompts de TEXTO (o formato de caixas no preditor de vídeo
                     da Meta ainda não foi verificado).
  * "ultralytics" -> SAM3VideoSemanticPredictor (texto ou caixas).
  * "auto"        -> texto: tenta Meta e, se falhar ANTES do primeiro frame,
                     cai para o Ultralytics; caixas: Ultralytics.

Os dois exigem sam3.pt (o sam3.1_multiplex.pt não é usado aqui).
O trecho é gravado num mp4 temporário (frame exibido + seguintes) para não
carregar o vídeo inteiro na memória.
"""

import os
import tempfile

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

META_PROB_THRESH = 0.5   # output_prob_thresh dos exemplos oficiais da Meta


def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def parse_meta_outputs(outputs):
    """Converte `outputs` da API da Meta em (masks[N,H,W] uint8, scores[N], ids[N]).

    Formato visto nos exemplos da Meta/SAM 3.1:
        {"out_obj_ids", "out_probs", "out_boxes_xywh", "out_binary_masks"}
    Também aceita {obj_id: {"mask"/"segmentation", "score"/"prob"}} (documentação
    de terceiros), já que o formato exato pode variar entre versões.
    """
    empty = (np.empty((0, 0, 0), np.uint8), np.empty((0,), np.float32), None)
    if not outputs:
        return empty

    if isinstance(outputs, dict) and "out_obj_ids" in outputs:
        ids = _to_numpy(outputs["out_obj_ids"])
        ids = np.asarray(ids).astype(int).reshape(-1) if ids is not None else None
        masks = _to_numpy(outputs.get("out_binary_masks"))
        if masks is None or ids is None or len(ids) == 0:
            return empty
        masks = np.asarray(masks)
        if masks.ndim == 2:
            masks = masks[None]
        probs = _to_numpy(outputs.get("out_probs"))
        probs = (np.asarray(probs, dtype=np.float32).reshape(-1)
                 if probs is not None else np.ones(len(ids), np.float32))
        return (masks > 0).astype(np.uint8), probs, ids

    if isinstance(outputs, dict):
        ids, masks, scores = [], [], []
        for obj_id, data in outputs.items():
            if not isinstance(data, dict):
                continue
            mask = None
            for key in ("mask", "binary_mask", "segmentation", "out_binary_mask"):
                if data.get(key) is not None:
                    mask = _to_numpy(data[key])
                    break
            if mask is None:
                continue
            mask = np.asarray(mask)
            if mask.ndim == 3:
                mask = mask[0]
            ids.append(int(obj_id))
            masks.append((mask > 0).astype(np.uint8))
            score = data.get("score", data.get("prob", 1.0))
            scores.append(float(score) if score is not None else 1.0)
        if not masks:
            return empty
        return (np.stack(masks), np.asarray(scores, np.float32),
                np.asarray(ids, dtype=int))
    return empty


class _Cancelled(Exception):
    """Cancelado pelo usuário durante a preparação do clipe."""


class SAM3VideoThread(QThread):
    # masks (N,H,W), scores (N,), track_ids (N,) ou None, frame_num, índice no trecho
    frame_result = pyqtSignal(object, object, object, int, int)
    progress = pyqtSignal(int, int)      # frames_feitos, total
    finished_ok = pyqtSignal(int)        # frames processados
    error = pyqtSignal(str)
    info = pyqtSignal(str)               # avisos (ex.: fallback de motor)

    def __init__(self, model_path, device, video_path, first_frame,
                 start_pos, n_frames, base_frame_num,
                 text=None, bboxes=None, backend="auto", clip_path=None, parent=None):
        super().__init__(parent)
        self.model_path = str(model_path)
        self.device = device
        self.video_path = video_path
        self.first_frame = first_frame          # frame exibido (onde os exemplos foram desenhados)
        self.start_pos = int(start_pos)         # posição do próximo frame a ler no vídeo
        self.n_frames = int(n_frames)
        self.base_frame_num = int(base_frame_num)
        self.text = text
        self.bboxes = [list(map(float, b)) for b in bboxes] if bboxes else None
        self.backend = backend
        self.clip_path = clip_path      # clipe já gravado pelo app (evita saltos no vídeo)
        self._cancel = False
        self._emitted = 0
        self._diag = ""

    def cancel(self):
        self._cancel = True

    # ------------------------------------------------------------------
    # CLIP TEMPORÁRIO
    # ------------------------------------------------------------------

    def _write_clip(self):
        """Grava first_frame + frames seguintes num mp4 temporário."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        fd, clip_path = tempfile.mkstemp(suffix=".mp4", prefix="isea_sam3_")
        os.close(fd)
        writer = cv2.VideoWriter(
            clip_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create temporary clip.")

        try:
            first = self.first_frame
            if first.shape[1] != width or first.shape[0] != height:
                first = cv2.resize(first, (width, height))
            writer.write(first)
            written = 1

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            method = "seek"
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_pos)
            ok, frame = cap.read()
            if not ok and not self._cancel:
                # Alguns codecs/containers falham no salto por índice: reabre e
                # avança sequencialmente até a posição desejada (mais lento).
                method = "sequential"
                cap.release()
                cap = cv2.VideoCapture(self.video_path)
                skipped = 0
                while skipped < self.start_pos and cap.grab():
                    skipped += 1
                ok, frame = cap.read()

            while ok and written < self.n_frames and not self._cancel:
                writer.write(frame)
                written += 1
                if written >= self.n_frames:
                    break
                ok, frame = cap.read()

            self._diag = (
                f"frames written={written}, requested={self.n_frames}, "
                f"start_pos={self.start_pos}, video frames={total}, "
                f"read method={method}, cancelled={self._cancel}, "
                f"video={os.path.basename(str(self.video_path))}"
            )
        finally:
            writer.release()
            cap.release()

        self.n_frames = written
        return clip_path

    def _emit_frame(self, masks, scores, ids, index):
        self._emitted += 1
        self.frame_result.emit(
            masks, scores, ids, self.base_frame_num + index, index)
        self.progress.emit(index + 1, self.n_frames)

    # ------------------------------------------------------------------
    # MOTOR 1: biblioteca oficial da Meta (somente texto)
    # ------------------------------------------------------------------

    def _run_meta(self, clip_path):
        from sam3.model_builder import build_sam3_video_predictor

        kwargs = {}
        if os.path.exists(self.model_path):
            kwargs["checkpoint_path"] = self.model_path
        try:
            predictor = build_sam3_video_predictor(gpus_to_use=[0], **kwargs)
        except TypeError:
            predictor = build_sam3_video_predictor(**kwargs)

        session_id = None
        try:
            start = predictor.handle_request(
                request=dict(type="start_session", resource_path=clip_path))
            session_id = start["session_id"]

            # frame_index=0 é o frame exibido (primeiro frame do clipe)
            predictor.handle_request(request=dict(
                type="add_prompt", session_id=session_id, frame_index=0,
                text=self.text, output_prob_thresh=META_PROB_THRESH))

            for response in predictor.handle_stream_request(request=dict(
                    type="propagate_in_video", session_id=session_id,
                    propagation_direction="forward",
                    output_prob_thresh=META_PROB_THRESH)):
                if self._cancel:
                    break
                index = int(response["frame_index"])
                masks, scores, ids = parse_meta_outputs(response.get("outputs"))
                self._emit_frame(masks, scores, ids, index)
        finally:
            if session_id is not None:
                try:
                    predictor.handle_request(
                        request=dict(type="close_session", session_id=session_id))
                except Exception:
                    pass
            shutdown = getattr(predictor, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # MOTOR 2: Ultralytics (texto ou caixas)
    # ------------------------------------------------------------------

    def _build_ultralytics_predictor(self):
        from ultralytics.models.sam import SAM3VideoSemanticPredictor

        overrides = {
            "conf": 0.25,
            "task": "segment",
            "mode": "predict",
            "imgsz": 448,            # múltiplo de 14; reduz custo por frame
            "model": self.model_path,
            "device": self.device,
            "verbose": False,
            "save": False,
        }
        if str(self.device).startswith("cuda"):
            try:
                return SAM3VideoSemanticPredictor(
                    overrides={**overrides, "quantize": 16})  # FP16
            except (SyntaxError, KeyError, TypeError, ValueError):
                pass  # versão do ultralytics sem 'quantize'
        return SAM3VideoSemanticPredictor(overrides=overrides)

    @staticmethod
    def _extract_ultralytics(result):
        masks = None
        if getattr(result, "masks", None) is not None:
            masks = _to_numpy(result.masks.data)
        if masks is None:
            masks = np.empty((0, 0, 0), dtype=np.uint8)

        scores = np.empty((0,), dtype=np.float32)
        ids = None
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            conf = _to_numpy(boxes.conf)
            if conf is not None:
                scores = conf
            box_ids = getattr(boxes, "id", None)
            if box_ids is not None:
                ids = _to_numpy(box_ids)
        return masks, scores, ids

    def _run_ultralytics(self, clip_path):
        predictor = self._build_ultralytics_predictor()
        kwargs = {"source": clip_path, "stream": True}
        if self.bboxes:
            kwargs["bboxes"] = self.bboxes
            kwargs["labels"] = [1] * len(self.bboxes)
        else:
            kwargs["text"] = [self.text]
        for index, result in enumerate(predictor(**kwargs)):
            if self._cancel:
                break
            masks, scores, ids = self._extract_ultralytics(result)
            self._emit_frame(masks, scores, ids, index)

    # ------------------------------------------------------------------

    def run(self):
        clip_path = None
        failure = None
        try:
            clip_path = self.clip_path or self._write_clip()
            if self._cancel:
                return_cancelled = True
            else:
                return_cancelled = False
                if self.n_frames < 2:
                    raise RuntimeError(
                        "Clip too short to propagate (need at least 2 frames). "
                        f"[{self._diag}]")
                self.progress.emit(0, self.n_frames)
            if return_cancelled:
                raise _Cancelled()

            use_meta = (self.backend in ("auto", "meta")) and not self.bboxes
            if self.backend == "meta" and self.bboxes:
                raise RuntimeError(
                    "Exemplar boxes are not supported by the Meta backend yet.")

            if use_meta:
                try:
                    self._run_meta(clip_path)
                except Exception as meta_error:  # noqa: BLE001
                    # só cai para o Ultralytics se nada foi emitido ainda
                    if self.backend == "meta" or self._emitted > 0 or self._cancel:
                        raise
                    self.info.emit(
                        f"Meta sam3 unavailable ({meta_error}); using Ultralytics.")
                    self._run_ultralytics(clip_path)
            else:
                self._run_ultralytics(clip_path)
        except _Cancelled:
            pass
        except Exception as error:  # noqa: BLE001
            failure = str(error)
        finally:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()   # libera a VRAM do modelo de vídeo
            except Exception:
                pass
            if clip_path and os.path.exists(clip_path):
                try:
                    os.remove(clip_path)
                except OSError:
                    pass

        if failure is not None:
            self.error.emit(failure)
        else:
            self.finished_ok.emit(self._emitted)