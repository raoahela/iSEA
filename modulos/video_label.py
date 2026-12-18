import cv2
import uuid
import numpy as np
from pathlib import Path
from PyQt6.QtCore import Qt, QPointF, QRect, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QPen, QColor, QImage, QPolygonF, QCursor
from PyQt6.QtWidgets import QLabel, QSizePolicy

class VideoLabel(QLabel):
    # Sinais para comunicação com o main window
    hover_point = pyqtSignal(int, int, int)  # x, y, frame_num (coordenadas do frame original)
    hover_cleared = pyqtSignal()
    mask_confirmed = pyqtSignal(dict)  # Máscara confirmada pelo clique
    sam_prompt_points_changed = pyqtSignal(object, int)
    label_change_requested = pyqtSignal(object)  # anotação cuja label deve ser trocada
    exemplar_run_requested = pyqtSignal()   # Enter no modo exemplar
    exemplar_cancel_requested = pyqtSignal()  # Esc no modo exemplar

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drawing_enabled = False
        self.obb_annotation_enabled = True
        self.obb_drawing_stage = 0
        self.obb_edge_start = QPointF()
        self.obb_edge_end = QPointF()
        self.obb_preview_point = QPointF()
        # Modo "exemplos visuais" do SAM 3: caixas temporárias (não viram anotações)
        self.exemplar_mode = False
        self.exemplar_boxes_norm = []   # [(x1, y1, x2, y2)] normalizado 0..1
        self.exemplar_frame = None      # frame em que as caixas foram desenhadas
        self._exemplar_drawing = False
        self._exemplar_start = QPointF()
        self._exemplar_end = QPointF()
        self.hover_segmentation_enabled = False  # Modo hover-to-segment (SAM)
        self.current_class = None
        self.drawing_color = QColor(Qt.GlobalColor.green)
        self.active_annotations = []
        self.drawing = False
        self.delete_box_size = 16
        self.delete_box_offset = 4
        self.original_width = None
        self.original_height = None

        # Sistema de anotações por frame
        self.frame_annotations = {}
        self.current_frame_num = 0

        self.annotation_display_ms = 1000
        self.annotation_timers = {}

        # Mouse state
        self.mouse_state = "normal"
        self.start_point = QPointF()
        self.end_point = QPointF()

        # Visual configs
        self.handle_size = 8
        self.resize_handle_size = 10
        self._resize_state = None
        self.selection_color = QColor(255, 255, 0, 128)
        self.hover_color = QColor(255, 255, 255, 64)

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._aspect_ratio = None
        self.video_rect = None
        self._pixmap = None

        # Hover detection
        self.hovered_annotation = None

        # Preview de máscara do SAM (hover-to-segment)
        self.preview_mask = None
        self.preview_mask_color = QColor(0, 200, 255, 120)
        self.preview_mask_border = QColor(0, 200, 255, 220)
        self.preview_active = False
        self.last_hover_pos = None
        self.sam_refinement_points = []
        self.sam_refinement_frame = None
        self.hover_debounce_timer = QTimer(self)
        self.hover_debounce_timer.setSingleShot(True)
        self.hover_debounce_timer.timeout.connect(self._process_hover)
        self.hover_delay_ms = 25  # MUDANÇA: era 80ms, agora 25ms

        # Máscaras confirmadas (clicadas)
        self.confirmed_masks = {}
        self.dataset_mode = False

        # ===== CURSORES CONTEXTUAIS =====
        self.cursor_default = QCursor(Qt.CursorShape.ArrowCursor)
        self.cursor_drawing = QCursor(Qt.CursorShape.CrossCursor)
        self.cursor_sam = QCursor(Qt.CursorShape.CrossCursor)
        self.cursor_wait = QCursor(Qt.CursorShape.WaitCursor)
        # Flag para saber se SAM está processando a máscara
        self.sam_processing = False

        # Posição atual do mouse para auto-hide de labels
        self.mouse_pos = None

    def setPixmap(self, pixmap):
        self._pixmap = pixmap
        self.update_display()

    def update_display(self):
        if self._pixmap is None:
            return

        scaled_pixmap = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.video_x = (self.width() - scaled_pixmap.width()) // 2
        self.video_y = (self.height() - scaled_pixmap.height()) // 2
        self.video_rect = QRect(self.video_x, self.video_y,
                              scaled_pixmap.width(), scaled_pixmap.height())

        super().setPixmap(scaled_pixmap)

    def resizeEvent(self, event):
        self.update_display()
        super().resizeEvent(event)

    def set_video_rect(self, rect):
        self.video_rect = rect

    def get_video_rect(self):
        return self.video_rect if self.video_rect else self.rect()

    def reset_annotations(self):
        self.active_annotations = []
        self.update()

    def _get_original_dimensions(self):
        main_window = self.window()
        original_width, original_height = 1920, 1080

        if hasattr(main_window, 'video_width') and hasattr(main_window, 'video_height'):
            original_width = main_window.video_width
            original_height = main_window.video_height
        elif hasattr(main_window, 'cap') and main_window.cap is not None:
            try:
                original_width = int(main_window.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                original_height = int(main_window.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            except:
                pass
        elif hasattr(main_window, 'current_frame') and main_window.current_frame is not None:
            original_height, original_width = main_window.current_frame.shape[:2]

        return original_width, original_height

    def _get_displayed_frame_dimensions(self):
        if self.original_width and self.original_height:
            return self.original_width, self.original_height
        return self._get_original_dimensions()

    def _widget_to_frame_coords(self, widget_pos):
        video_rect = self.get_video_rect()
        if not video_rect or video_rect.width() == 0 or video_rect.height() == 0:
            return None

        rel_pos = widget_pos - video_rect.topLeft()
        original_width, original_height = self._get_displayed_frame_dimensions()

        frame_x = int(rel_pos.x() * (original_width / video_rect.width()))
        frame_y = int(rel_pos.y() * (original_height / video_rect.height()))

        frame_x = max(0, min(frame_x, original_width - 1))
        frame_y = max(0, min(frame_y, original_height - 1))

        return frame_x, frame_y

    # ------------------------------------------------------------------
    # MODO EXEMPLOS VISUAIS (SAM 3)
    # ------------------------------------------------------------------

    def set_exemplar_mode(self, enabled):
        self.exemplar_mode = bool(enabled)
        self.clear_exemplar_boxes()
        if self.exemplar_mode:
            self.setFocus()
            self.setCursor(self.cursor_drawing)
        else:
            self.unsetCursor()
        self.update()

    def clear_exemplar_boxes(self):
        self.exemplar_boxes_norm = []
        self.exemplar_frame = None
        self._exemplar_drawing = False

    def _norm_in_video(self, pos, video_rect):
        p = pos - video_rect.topLeft()
        x = max(0.0, min(p.x() / video_rect.width(), 1.0))
        y = max(0.0, min(p.y() / video_rect.height(), 1.0))
        return QPointF(x, y)

    def _draw_exemplar_boxes(self, painter, video_rect):
        if not self.exemplar_mode or not video_rect:
            return
        w, h = video_rect.width(), video_rect.height()
        if self.exemplar_frame in (None, self.current_frame_num):
            painter.setPen(QPen(QColor(255, 200, 0), 3))
            for i, (x1, y1, x2, y2) in enumerate(self.exemplar_boxes_norm, 1):
                rect = QRect(video_rect.left() + int(x1 * w),
                             video_rect.top() + int(y1 * h),
                             int((x2 - x1) * w), int((y2 - y1) * h))
                painter.setPen(QPen(QColor(255, 200, 0), 3))
                painter.drawRect(rect)
                tag = QRect(rect.left(), rect.top() - 20, 22, 20)
                painter.fillRect(tag, QColor(255, 200, 0))
                painter.setPen(QPen(QColor(0, 0, 0)))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, str(i))
        if self._exemplar_drawing:
            painter.setPen(QPen(QColor(255, 200, 0), 3, Qt.PenStyle.DashLine))
            x1 = min(self._exemplar_start.x(), self._exemplar_end.x())
            y1 = min(self._exemplar_start.y(), self._exemplar_end.y())
            x2 = max(self._exemplar_start.x(), self._exemplar_end.x())
            y2 = max(self._exemplar_start.y(), self._exemplar_end.y())
            painter.drawRect(QRect(video_rect.left() + int(x1 * w),
                                   video_rect.top() + int(y1 * h),
                                   int((x2 - x1) * w), int((y2 - y1) * h)))

    def _annotation_at(self, pos):
        """Retorna a anotação (bbox ou máscara) sob `pos` (coords do widget).
        Em caso de sobreposição, escolhe a de menor área."""
        video_rect = self.get_video_rect()
        if not video_rect or not video_rect.contains(pos):
            return None
        coords = self._widget_to_frame_coords(pos)
        if coords is None:
            return None
        fx, fy = coords
        ow, oh = self._get_displayed_frame_dimensions()
        if not ow or not oh:
            return None

        best, best_area = None, None

        # bboxes (coordenadas em pixels do frame original)
        for ann in self.active_annotations:
            if ann.get("type") == "segmentation":
                continue
            try:
                x1, y1, x2, y2 = (ann["x1"], ann["y1"], ann["x2"], ann["y2"])
            except KeyError:
                continue
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                area = max(1, (x2 - x1) * (y2 - y1))
                if best is None or area < best_area:
                    best, best_area = ann, area

        # máscaras confirmadas (mesmos frames que o paintEvent desenha)
        if getattr(self, "dataset_mode", False):
            frames = [self.current_frame_num]
        else:
            frames = [self.current_frame_num, self.current_frame_num - 1]
        for fr in frames:
            for m in self.confirmed_masks.get(fr, []):
                mask = m.get("mask")
                if mask is None:
                    continue
                mh, mw = mask.shape[:2]
                mx = int(fx * mw / ow)
                my = int(fy * mh / oh)
                if 0 <= mx < mw and 0 <= my < mh and mask[my, mx] > 0:
                    area = int((mask > 0).sum())
                    if best is None or area < best_area:
                        best, best_area = m, area
        return best

    def _request_label_change_at(self, pos):
        ann = self._annotation_at(pos)
        if ann is None:
            return False
        # adia p/ fora do evento do mouse (o diálogo é modal)
        QTimer.singleShot(0, lambda a=ann: self.label_change_requested.emit(a))
        return True

    @staticmethod
    def _annotation_frame_points(annotation):
        points = annotation.get("obb_points")
        if points and len(points) == 4:
            return [(float(x), float(y)) for x, y in points]
        return [
            (float(annotation["x1"]), float(annotation["y1"])),
            (float(annotation["x2"]), float(annotation["y1"])),
            (float(annotation["x2"]), float(annotation["y2"])),
            (float(annotation["x1"]), float(annotation["y2"])),
        ]

    def _resize_handle_at(self, pos):
        video_rect = self.get_video_rect()
        if not video_rect or not video_rect.contains(pos):
            return None

        width, height = self._get_displayed_frame_dimensions()
        if not width or not height:
            return None

        half_size = self.resize_handle_size // 2
        for annotation in reversed(self.active_annotations):
            if annotation.get("type") == "segmentation":
                continue
            try:
                points = self._annotation_frame_points(annotation)
            except (KeyError, TypeError, ValueError):
                continue

            for index, (x, y) in enumerate(points):
                handle_x = video_rect.left() + x * video_rect.width() / width
                handle_y = video_rect.top() + y * video_rect.height() / height
                handle_rect = QRect(
                    int(handle_x) - half_size,
                    int(handle_y) - half_size,
                    self.resize_handle_size,
                    self.resize_handle_size,
                )
                if handle_rect.contains(pos):
                    return annotation, index, points
        return None

    def _apply_annotation_resize(self, annotation, corner_index, original_points, pos):
        video_rect = self.get_video_rect()
        width, height = self._get_displayed_frame_dimensions()
        if not video_rect or not width or not height:
            return

        frame_pos = self._widget_to_frame_coords(pos)
        if frame_pos is None:
            return
        dragged = np.array(frame_pos, dtype=float)
        points = np.asarray(original_points, dtype=float)
        opposite_index = (corner_index + 2) % 4
        opposite = points[opposite_index]

        if annotation.get("obb_points"):
            first_axis = points[(corner_index - 1) % 4] - opposite
            second_axis = points[(corner_index + 1) % 4] - opposite
            first_length = np.linalg.norm(first_axis)
            second_length = np.linalg.norm(second_axis)
            if first_length == 0 or second_length == 0:
                return

            first_axis /= first_length
            second_axis /= second_length
            delta = dragged - opposite
            first_size = max(1.0, float(np.dot(delta, first_axis)))
            second_size = max(1.0, float(np.dot(delta, second_axis)))

            def resized_points(scale):
                first_edge = first_axis * first_size * scale
                second_edge = second_axis * second_size * scale
                result = points.copy()
                result[opposite_index] = opposite
                result[(corner_index - 1) % 4] = opposite + first_edge
                result[(corner_index + 1) % 4] = opposite + second_edge
                result[corner_index] = opposite + first_edge + second_edge
                return result

            scale = 1.0
            resized = resized_points(scale)
            while (
                np.any(resized[:, 0] < 0)
                or np.any(resized[:, 0] > width - 1)
                or np.any(resized[:, 1] < 0)
                or np.any(resized[:, 1] > height - 1)
            ) and scale > 0.01:
                scale *= 0.9
                resized = resized_points(scale)

            annotation["obb_points"] = [
                (float(x), float(y)) for x, y in resized
            ]
            points = resized
        else:
            updated = points.copy()
            updated[corner_index] = dragged
            points = updated

        annotation["x1"] = int(np.clip(np.min(points[:, 0]), 0, width - 1))
        annotation["y1"] = int(np.clip(np.min(points[:, 1]), 0, height - 1))
        annotation["x2"] = int(np.clip(np.max(points[:, 0]), 0, width - 1))
        annotation["y2"] = int(np.clip(np.max(points[:, 1]), 0, height - 1))

    def mouseDoubleClickEvent(self, event):
        # Duplo clique troca a label quando nenhuma ferramenta está ativa.
        # (Com ferramenta ativa, use Ctrl+clique.)
        if (event.button() == Qt.MouseButton.LeftButton
                and not self.drawing_enabled
                and not self.hover_segmentation_enabled):
            if self._request_label_change_at(event.position().toPoint()):
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        video_rect = self.get_video_rect()
        pos = event.position().toPoint()

        # Ctrl+clique esquerdo: trocar label da anotação sob o cursor (funciona em qualquer modo)
        if (event.button() == Qt.MouseButton.LeftButton
                and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)):
            if self._request_label_change_at(pos):
                event.accept()
                return

        # ===== NOVO: X das máscaras confirmadas (funciona SEMPRE, sem precisar de modo) =====
        if event.button() == Qt.MouseButton.LeftButton and video_rect and video_rect.contains(pos):
            frame = self.current_frame_num
            for mask_data in self.confirmed_masks.get(frame, []):
                dr = mask_data.get("delete_rect")
                if dr and dr.contains(pos):
                    self.remove_annotation(mask_data)
                    return

            # X das bboxes também sempre (opcional — antes só funcionava em modo anotação)
            for ann in self.active_annotations:
                if ann.get("delete_rect") and ann["delete_rect"].contains(pos):
                    self.remove_annotation(ann)
                    return

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.drawing_enabled
            and not self.hover_segmentation_enabled
        ):
            handle = self._resize_handle_at(pos)
            if handle:
                annotation, corner_index, points = handle
                self._resize_state = {
                    "annotation": annotation,
                    "corner_index": corner_index,
                    "points": points,
                }
                self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
                event.accept()
                return

        # Modo exemplos visuais (SAM 3): botão esquerdo desenha, direito remove
        if self.exemplar_mode and video_rect and video_rect.contains(pos):
            if event.button() == Qt.MouseButton.LeftButton:
                self.setFocus()
                self._exemplar_start = self._norm_in_video(pos, video_rect)
                self._exemplar_end = self._exemplar_start
                self._exemplar_drawing = True
                self.update()
            elif event.button() == Qt.MouseButton.RightButton:
                p = self._norm_in_video(pos, video_rect)
                for i, (x1, y1, x2, y2) in enumerate(self.exemplar_boxes_norm):
                    if x1 <= p.x() <= x2 and y1 <= p.y() <= y2:
                        del self.exemplar_boxes_norm[i]
                        break
                self.update()
            return

        if not self.drawing_enabled and not self.hover_segmentation_enabled:
            return

        # Sem imagem/vídeo carregado: nunca iniciar desenho
        if self._pixmap is None or self._pixmap.isNull():
            return

        if not video_rect.contains(pos):
            return

        if self.hover_segmentation_enabled and event.button() in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        ):
            frame_coords = self._widget_to_frame_coords(pos)
            if frame_coords:
                self.setFocus()
                self.hover_debounce_timer.stop()
                if self.sam_refinement_frame != self.current_frame_num:
                    self.sam_refinement_points = []
                    self.sam_refinement_frame = self.current_frame_num
                label = 1 if event.button() == Qt.MouseButton.LeftButton else 0
                self.sam_refinement_points.append((*frame_coords, label))
                self.sam_prompt_points_changed.emit(
                    self.sam_refinement_points.copy(), self.current_frame_num
                )
                self.update()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            # MANUAL DRAWING MODE
            if self.drawing_enabled:
                adjusted_pos = pos - video_rect.topLeft()
                video_size = video_rect.size()
                point = QPointF(adjusted_pos.x() / video_size.width(),
                                adjusted_pos.y() / video_size.height())
                if self.obb_annotation_enabled:
                    if self.obb_drawing_stage == 0:
                        self.obb_edge_start = point
                        self.obb_edge_end = point
                        self.obb_preview_point = point
                        self.obb_drawing_stage = 1
                        self.drawing = True
                    elif self.obb_drawing_stage == 2:
                        self.obb_preview_point = point
                        self.obb_drawing_stage = 3
                    self.update()
                    return

                self.start_point = point
                self.end_point = self.start_point
                self.drawing = True
                self.update()
                return

        if event.button() == Qt.MouseButton.RightButton:
            self.delete_annotation_at(pos, video_rect)

    def keyPressEvent(self, event):
        if self.obb_drawing_stage and event.key() == Qt.Key.Key_Escape:
            self.obb_drawing_stage = 0
            self.drawing = False
            self.update()
            event.accept()
            return

        if self.exemplar_mode:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.exemplar_run_requested.emit()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.exemplar_cancel_requested.emit()
                event.accept()
                return

        if self.hover_segmentation_enabled:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if self.preview_active and self.preview_mask is not None:
                    self._confirm_preview_mask()
                    event.accept()
                    return
            elif event.key() == Qt.Key.Key_Escape:
                self._clear_preview()
                event.accept()
                return
            elif (
                event.key() == Qt.Key.Key_Z
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            ):
                self.undo_sam_prompt_point()
                event.accept()
                return

        super().keyPressEvent(event)

    def undo_sam_prompt_point(self):
        """Remove o ultimo ponto de refinamento do SAM."""
        if not self.hover_segmentation_enabled or not self.sam_refinement_points:
            return False

        if self.sam_refinement_frame != self.current_frame_num:
            self._clear_preview()
            return False

        self.sam_refinement_points.pop()

        if not self.sam_refinement_points:
            self.preview_mask = None
            self.preview_active = False
            self.last_hover_pos = None
            self.sam_refinement_frame = None
            self.hover_cleared.emit()
        else:
            self.sam_prompt_points_changed.emit(
                self.sam_refinement_points.copy(), self.current_frame_num
            )

        self.update()
        return True

    def _confirm_preview_mask(self):
        main_window = self.window()
        original_width, original_height = self._get_displayed_frame_dimensions()

        if (
            self.sam_refinement_points
            and self.sam_refinement_frame != self.current_frame_num
        ):
            self._clear_preview()
            return

        if self.preview_mask is None:
            return

        # ---- LOG: estatísticas da máscara ----
        mask_area = int(np.sum(self.preview_mask > 0))
        total_area = self.preview_mask.shape[0] * self.preview_mask.shape[1]
        coverage = mask_area / total_area if total_area > 0 else 0.0

        # FILTRO: Rejeitar máscaras que cobrem mais de 80% do frame (provavelmente fundo)
        if coverage > 0.80:
            self._clear_preview()
            main_window.status_label.setText("SAM: Nenhum objeto detectado no ponto")
            return

        if coverage < 0.0001:
            self._clear_preview()
            return

        from skimage import measure
        contours = measure.find_contours(self.preview_mask, 0.5)
        if not contours:
            return

        main_contour = max(contours, key=lambda c: len(c))

        h, w = self.preview_mask.shape[:2]
        # find_contours devolve (linha, coluna) = (y, x).
        # CONVENÇÃO ÚNICA: polygon = [(x, y), ...] em PIXELS absolutos da imagem.
        # A normalização (x/w, y/h) só acontece ao gravar o .txt.
        polygon_px = [(float(col), float(row)) for row, col in main_contour]

        # Calcular bbox a partir da máscara para compatibilidade com o dock
        ys, xs = np.where(self.preview_mask > 0)
        if len(xs) == 0:
            self._clear_preview()
            return

        x1_px = int(np.min(xs))
        y1_px = int(np.min(ys))
        x2_px = int(np.max(xs))
        y2_px = int(np.max(ys))

        # CORREÇÃO: No modo dataset, usar dataset_index como frame_number para consistência
        if getattr(main_window, 'dataset_mode', False):
            frame_num = getattr(main_window, 'dataset_index', main_window.current_frame_num)
        else:
            frame_num = main_window.current_frame_num


        seg_annotation = {
            "type": "segmentation",
            "class": self.current_class or "unknown",
            "confidence": 1.0,
            "frame_number": frame_num,
            "timestamp": main_window.get_video_timestamp(main_window.current_frame_num),
            "video_path": main_window.video_path or "Live",
            "mask": self.preview_mask.copy(),
            "polygon": polygon_px,
            "frame_source": (main_window.video_path, main_window.current_frame_num),
            "frame_dimensions": f"{original_width}x{original_height}",
            "bbox_id": str(uuid.uuid4())[:8],
            "source": "hover_sam",
            # Campos bbox para compatibilidade com dock/histórico
            "x1": x1_px,
            "y1": y1_px,
            "x2": x2_px,
            "y2": y2_px,
            "label": self.current_class or "unknown",
        }

        frame = frame_num
        if frame not in self.confirmed_masks:
            self.confirmed_masks[frame] = []
        self.confirmed_masks[frame].append(seg_annotation)

        # NÃO adicionar a frame_annotations para evitar duplicação no paintEvent
        # As segmentações são desenhadas separadamente via confirmed_masks
        # Apenas adicionar ao histórico via sinal

        self.mask_confirmed.emit(seg_annotation)

        self._clear_preview()

        if hasattr(main_window, 'add_manual_annotation_to_history'):
            main_window.add_manual_annotation_to_history(seg_annotation)

        self.update()

    def _clear_preview(self):
        self.preview_mask = None
        self.preview_active = False
        self.last_hover_pos = None
        self.sam_refinement_points = []
        self.sam_refinement_frame = None
        self.hover_cleared.emit()
        self.update()

    def set_sam_processing(self, processing: bool):
        """Chamado pelo VideoAnnotator quando SAM começa/termina de processar."""
        self.sam_processing = processing
        # Forçar reavaliação do cursor na posição atual do mouse
        self._update_cursor_at_current_pos()

    def _update_cursor_at_current_pos(self):
        """Reavalia o cursor correto baseado na posição atual do mouse."""
        from PyQt6.QtGui import QCursor as QtCursor
        global_pos = QtCursor.pos()
        local_pos = self.mapFromGlobal(global_pos)
        video_rect = self.get_video_rect()

        if not video_rect or not video_rect.contains(local_pos):
            self.setCursor(self.cursor_default)
            return

        # Reaplicar a lógica do mouseMoveEvent para definir cursor correto

        # 2. Modo Hover SAM
        if self.hover_segmentation_enabled:
            if self.sam_processing:
                self.setCursor(self.cursor_wait)
            else:
                self.setCursor(self.cursor_sam)
            return

        # 3. Modo Anotação Manual
        if self.drawing_enabled:
            self.setCursor(self.cursor_drawing)
            return

        # 4. Padrão
        self.setCursor(self.cursor_default)

    def mouseMoveEvent(self, event):
        video_rect = self.get_video_rect()
        pos = event.position().toPoint()

        # SEMPRE rastrear posição do mouse para auto-hide de labels
        self.mouse_pos = pos

        # Modo exemplos visuais (SAM 3)
        if self.exemplar_mode:
            self.setCursor(self.cursor_drawing)
            if self._exemplar_drawing and video_rect:
                self._exemplar_end = self._norm_in_video(pos, video_rect)
            self.update()
            return

        # 2. Modo Hover SAM
        if self.hover_segmentation_enabled:
            if (
                self.sam_refinement_points
                and self.sam_refinement_frame != self.current_frame_num
            ):
                self._clear_preview()

            if video_rect and video_rect.contains(pos):
                # Cross normal durante hover, ampulheta enquanto processa
                if self.sam_processing:
                    self.setCursor(self.cursor_wait)
                else:
                    self.setCursor(self.cursor_sam)

                if not self.sam_refinement_points:
                    frame_coords = self._widget_to_frame_coords(pos)
                    if frame_coords:
                        self.last_hover_pos = frame_coords
                        self.hover_debounce_timer.stop()
                        self.hover_debounce_timer.start(self.hover_delay_ms)
                else:
                    self.hover_debounce_timer.stop()
            else:
                self.setCursor(self.cursor_default)
                if self.preview_active and not self.sam_refinement_points:
                    self._clear_preview()
            return  # Importante: return aqui para não processar drawing

        # 3. Modo Anotação Manual
        if self.drawing_enabled:
            if self._resize_state:
                state = self._resize_state
                self._apply_annotation_resize(
                    state["annotation"], state["corner_index"],
                    state["points"], pos,
                )
                self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
                self.update()
                return
            if self._resize_handle_at(pos):
                self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
            else:
                self.setCursor(self.cursor_drawing)
            if self.drawing:
                video_rect = self.get_video_rect()
                if not video_rect:
                    return
                current_pos = event.position().toPoint() - video_rect.topLeft()
                video_size = video_rect.size()
                x = max(0, min(current_pos.x() / video_size.width(), 1.0))
                y = max(0, min(current_pos.y() / video_size.height(), 1.0))
                point = QPointF(x, y)
                if self.obb_annotation_enabled:
                    if self.obb_drawing_stage == 1:
                        self.obb_edge_end = point
                    else:
                        self.obb_preview_point = point
                else:
                    self.end_point = point
                self.update()
            else:
                # Não está desenhando, mas está em modo anotação
                # Forçar update para auto-hide de labels no hover
                self.update()
            return

        # 4. Padrão
        self.setCursor(self.cursor_default)
        # Forçar redesenho para atualizar auto-hide de labels no hover
        self.update()

    def _process_hover(self):
        if (
            self.last_hover_pos
            and self.hover_segmentation_enabled
            and not self.sam_refinement_points
        ):
            x, y = self.last_hover_pos
            # Usar o frame_num atual do VideoLabel (que deve estar sincronizado com VideoAnnotator)
            self.hover_point.emit(x, y, self.current_frame_num)

    def set_preview_mask(self, mask_data):
        if mask_data and "segmentation" in mask_data:
            mask = mask_data["segmentation"]

            # FILTRO: Não mostrar preview se máscara cobrir >80% do frame (fundo)
            mask_area = np.sum(mask > 0) if hasattr(mask, '__gt__') else np.sum(mask)
            total_area = mask.shape[0] * mask.shape[1]
            coverage = mask_area / total_area

            if coverage > 0.80:
                self.preview_mask = None
                self.preview_active = False
                self.last_hover_pos = None
                self.update()
                return

            self.preview_mask = mask
            self.preview_active = True
            self.update()
        else:
            pass

    def mouseReleaseEvent(self, event):
        if self._resize_state:
            state = self._resize_state
            self._apply_annotation_resize(
                state["annotation"], state["corner_index"],
                state["points"], event.position().toPoint(),
            )
            self._resize_state = None
            self._save_frame_labels_to_disk(
                state["annotation"].get("frame_number", self.current_frame_num)
            )
            self.update()
            event.accept()
            return

        if self.exemplar_mode and self._exemplar_drawing:
            video_rect = self.get_video_rect()
            self._exemplar_drawing = False
            if video_rect:
                end = self._norm_in_video(event.position().toPoint(), video_rect)
                x1 = min(self._exemplar_start.x(), end.x())
                y1 = min(self._exemplar_start.y(), end.y())
                x2 = max(self._exemplar_start.x(), end.x())
                y2 = max(self._exemplar_start.y(), end.y())
                if (x2 - x1) > 0.01 and (y2 - y1) > 0.01:
                    if self.exemplar_frame not in (None, self.current_frame_num):
                        self.exemplar_boxes_norm = []
                    self.exemplar_frame = self.current_frame_num
                    self.exemplar_boxes_norm.append((x1, y1, x2, y2))
            self.update()
            return

        main_window = self.window()

        if self.drawing and self.drawing_enabled and self.current_class:
            video_rect = self.get_video_rect()
            if not video_rect:
                return

            current_pos = event.position().toPoint() - video_rect.topLeft()
            video_size = video_rect.size()

            x = max(0, min(current_pos.x() / video_size.width(), 1.0))
            y = max(0, min(current_pos.y() / video_size.height(), 1.0))
            if self.obb_annotation_enabled:
                point = QPointF(x, y)
                if self.obb_drawing_stage == 1:
                    self.obb_edge_end = point
                    dx = point.x() - self.obb_edge_start.x()
                    dy = point.y() - self.obb_edge_start.y()
                    if (dx * dx + dy * dy) >= 0.0001:
                        self.obb_drawing_stage = 2
                    self.update()
                    return
                if self.obb_drawing_stage == 3:
                    self.obb_preview_point = point
                    corners = self._obb_preview_corners(point)
                    if corners and all(
                        0 <= p.x() <= 1 and 0 <= p.y() <= 1 for p in corners
                    ):
                        original_width, original_height = self._get_original_dimensions()
                        xs = [p.x() * original_width for p in corners]
                        ys = [p.y() * original_height for p in corners]
                        if max(xs) - min(xs) > 1 and max(ys) - min(ys) > 1:
                            main_window = self.window()
                            annotation = {
                                "x1": int(min(xs)), "y1": int(min(ys)),
                                "x2": int(max(xs)), "y2": int(max(ys)),
                                "obb_points": [
                                    (float(p.x() * original_width),
                                     float(p.y() * original_height))
                                    for p in corners
                                ],
                                "class": self.current_class,
                                "label": self.current_class,
                                "timestamp": main_window.get_video_timestamp(
                                    main_window.current_frame_num),
                                "confidence": 1.0,
                                "color": self.drawing_color.name(),
                                "frame_number": main_window.current_frame_num,
                                "coordinates_type": "pixels",
                                "frame_dimensions": f"{original_width}x{original_height}",
                                "video_path": main_window.video_path or "Live",
                                "frame_source": (
                                    main_window.video_path or "Live",
                                    main_window.current_frame_num),
                                "bbox_id": str(uuid.uuid4())[:8],
                                "type": "obb",
                            }
                            self.original_width = original_width
                            self.original_height = original_height
                            if main_window.current_frame_num not in self.frame_annotations:
                                self.frame_annotations[main_window.current_frame_num] = []
                            self.frame_annotations[main_window.current_frame_num].append(annotation)
                            self.active_annotations.append(annotation)
                            if hasattr(main_window, 'add_manual_annotation_to_history'):
                                main_window.add_manual_annotation_to_history(annotation)

                    self.obb_drawing_stage = 0
                    self.drawing = False
                    self.update()
                    return

            self.end_point = QPointF(x, y)
            self.drawing = False

            x1_norm = min(self.start_point.x(), self.end_point.x())
            y1_norm = min(self.start_point.y(), self.end_point.y())
            x2_norm = max(self.start_point.x(), self.end_point.x())
            y2_norm = max(self.start_point.y(), self.end_point.y())

            original_width, original_height = self._get_original_dimensions()
            self.original_width = original_width
            self.original_height = original_height

            min_size = 0.01
            if (x2_norm - x1_norm) > min_size and (y2_norm - y1_norm) > min_size:
                annotation = {
                    "x1": int(x1_norm * original_width),
                    "y1": int(y1_norm * original_height),
                    "x2": int(x2_norm * original_width),
                    "y2": int(y2_norm * original_height),
                    "class": self.current_class,
                    "timestamp": main_window.get_video_timestamp(main_window.current_frame_num),
                    "confidence": 1.0,
                    "color": self.drawing_color.name(),
                    "frame_number": main_window.current_frame_num,
                    "coordinates_type": "pixels",
                    "frame_dimensions": f"{original_width}x{original_height}",
                    "video_path": main_window.video_path or "Live",
                    "frame_source": (main_window.video_path or "Live", main_window.current_frame_num),
                    "bbox_id": str(uuid.uuid4())[:8]
                }

                if main_window.training_wizard is not None:
                    annotation["type"] = "training"
                else:
                    annotation["type"] = "manual"

                if main_window.current_frame_num not in self.frame_annotations:
                    self.frame_annotations[main_window.current_frame_num] = []
                self.frame_annotations[main_window.current_frame_num].append(annotation)

                self.active_annotations.append(annotation)

                if not main_window.paused:
                    bbox_id = annotation['bbox_id']
                    QTimer.singleShot(self.annotation_display_ms,
                                lambda: self.remove_annotation_completely(bbox_id))

                if hasattr(main_window, 'add_manual_annotation_to_history'):
                    main_window.add_manual_annotation_to_history(annotation)

            self.update()

    def update_active_annotations(self):
        all_frame_anns = self.frame_annotations.get(self.current_frame_num, [])
        self.active_annotations = [
            ann for ann in all_frame_anns 
            if ann.get("type") != "segmentation"
        ].copy()
        self.update()

    def _obb_preview_corners(self, point):
        width, height = self._get_original_dimensions()
        if not width or not height:
            return []

        start_x, start_y = self.obb_edge_start.x() * width, self.obb_edge_start.y() * height
        end_x, end_y = self.obb_edge_end.x() * width, self.obb_edge_end.y() * height
        point_x, point_y = point.x() * width, point.y() * height
        dx = end_x - start_x
        dy = end_y - start_y
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            return []

        perpendicular_x = -dy / length
        perpendicular_y = dx / length
        offset = ((point_x - start_x) * perpendicular_x
                  + (point_y - start_y) * perpendicular_y)
        shift_x = perpendicular_x * offset
        shift_y = perpendicular_y * offset
        return [
            QPointF(start_x / width, start_y / height),
            QPointF(end_x / width, end_y / height),
            QPointF((end_x + shift_x) / width, (end_y + shift_y) / height),
            QPointF((start_x + shift_x) / width, (start_y + shift_y) / height),
        ]

    def remove_annotation_completely(self, bbox_id: str):
        self.active_annotations = [
            a for a in self.active_annotations
            if a.get('bbox_id') != bbox_id
        ]

        frame = self.current_frame_num
        if frame in self.frame_annotations:
            self.frame_annotations[frame] = [
                a for a in self.frame_annotations[frame]
                if a.get('bbox_id') != bbox_id
            ]
            if not self.frame_annotations[frame]:
                del self.frame_annotations[frame]

        # Também remover de confirmed_masks se for segmentação
        if frame in self.confirmed_masks:
            self.confirmed_masks[frame] = [
                m for m in self.confirmed_masks[frame]
                if m.get('bbox_id') != bbox_id
            ]
            if not self.confirmed_masks[frame]:
                del self.confirmed_masks[frame]

        self.update()

    def remove_annotation(self, ann):
        main_window = self.window()
        frame = ann["frame_number"]
        bbox_id = ann.get("bbox_id")

        # Remover de active_annotations
        for i, a in enumerate(self.active_annotations):
            if a is ann:
                self.active_annotations.pop(i)
                break

        # Remover de frame_annotations
        if frame in self.frame_annotations:
            frame_anns = self.frame_annotations[frame]
            for i, a in enumerate(frame_anns):
                if a is ann:
                    frame_anns.pop(i)
                    break
            if not frame_anns:
                del self.frame_annotations[frame]

        # Remover de confirmed_masks (para segmentações)
        if frame in self.confirmed_masks:
            masks = self.confirmed_masks[frame]
            for i, m in enumerate(masks):
                if m.get("bbox_id") == bbox_id:
                    masks.pop(i)
                    break
            if not masks:
                del self.confirmed_masks[frame]

        # Remover do histórico principal
        if hasattr(main_window, 'segmentation_annotations'):
            indices_to_remove = []
            for i, seg in enumerate(main_window.segmentation_annotations):
                if seg.get("bbox_id") == bbox_id and seg.get("frame_number") == frame:
                    indices_to_remove.append(i)

            for i in reversed(indices_to_remove):
                seg = main_window.segmentation_annotations.pop(i)
                if hasattr(main_window.detections_dock, 'remove_detection'):
                    main_window.detections_dock.remove_detection(seg)

        if hasattr(main_window, 'remove_annotation_from_history'):
            main_window.remove_annotation_from_history(ann)
        elif hasattr(main_window.detections_dock, 'remove_detection'):
            main_window.detections_dock.remove_detection(ann)

        # NOVO: salvar labels no disco imediatamente (bbox + seg)
        self._save_frame_labels_to_disk(ann.get("frame_number", self.current_frame_num))

        self.update()

    def delete_annotation_at(self, pos, video_rect):
        x = (pos.x() - video_rect.left()) / video_rect.width()
        y = (pos.y() - video_rect.top())  / video_rect.height()

        # Verificar anotações bbox primeiro
        for ann in reversed(self.active_annotations):
            if ann["x1"] <= x <= ann["x2"] and ann["y1"] <= y <= ann["y2"]:
                self.remove_annotation(ann)
                return

        # Verificar segmentações confirmadas
        frame = self.current_frame_num
        if frame in self.confirmed_masks:
            for mask_data in reversed(self.confirmed_masks[frame]):
                mask = mask_data.get("mask")
                if mask is not None:
                    # Converter posição do widget para coordenadas da máscara
                    original_width, original_height = self._get_original_dimensions()
                    scale_x = original_width / video_rect.width()
                    scale_y = original_height / video_rect.height()
                    mask_x = int(x * scale_x)
                    mask_y = int(y * scale_y)

                    h, w = mask.shape[:2]
                    if 0 <= mask_x < w and 0 <= mask_y < h:
                        if mask[mask_y, mask_x] > 0:
                            self.remove_annotation(mask_data)
                            return

    def remove_annotation_by_id(self, bbox_id: str):
        self.active_annotations = [
            a for a in self.active_annotations
            if a.get('bbox_id') != bbox_id
        ]

        frame = self.current_frame_num
        if frame in self.frame_annotations:
            self.frame_annotations[frame] = [
                a for a in self.frame_annotations[frame]
                if a.get('bbox_id') != bbox_id
            ]

        # Também limpar confirmed_masks
        if frame in self.confirmed_masks:
            self.confirmed_masks[frame] = [
                m for m in self.confirmed_masks[frame]
                if m.get('bbox_id') != bbox_id
            ]

        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        video_rect = self.get_video_rect()
        if not video_rect:
            return

        painter.setClipRect(video_rect)

        # Desenhar preview da máscara SAM
        if self.preview_active and self.preview_mask is not None:
            self._draw_preview_mask(painter, video_rect)

        # Desenhar máscaras confirmadas (segmentações)
        if hasattr(self, 'confirmed_masks') and self.confirmed_masks:
            current = self.current_frame_num
            is_dataset = getattr(self, 'dataset_mode', False)
            for frame, masks in self.confirmed_masks.items():
                if is_dataset:
                    if frame != current:
                        continue
                else:
                    if frame not in (current, current - 1):
                        continue
                for mask_data in masks:
                    self._draw_confirmed_mask(painter, video_rect, mask_data)

        # Desenhar anotações ativas (bbox manuais) - EXCLUIR segmentações
        for ann in self.active_annotations:
            # Pular anotações de segmentação (são desenhadas separadamente via confirmed_masks)
            if ann.get("type") == "segmentation":
                continue

            # Verificar se tem coordenadas de bbox
            if not all(k in ann for k in ("x1", "y1", "x2", "y2")):
                continue

            color = QColor(ann.get("color", self.drawing_color.name()))
            painter.setPen(QPen(color, 4, Qt.PenStyle.SolidLine))

            original_width, original_height = self._get_original_dimensions()

            scale_x = video_rect.width() / original_width
            scale_y = video_rect.height() / original_height

            x1 = int(ann["x1"] * scale_x)
            y1 = int(ann["y1"] * scale_y)
            x2 = int(ann["x2"] * scale_x)
            y2 = int(ann["y2"] * scale_y)

            if ann.get("obb_points"):
                points = QPolygonF([
                    QPointF(video_rect.left() + float(px) * scale_x,
                            video_rect.top() + float(py) * scale_y)
                    for px, py in ann["obb_points"]
                ])
                painter.drawPolygon(points)
                rect = points.boundingRect().toAlignedRect()
            else:
                rect = QRect(
                    video_rect.left() + x1,
                    video_rect.top() + y1,
                    x2 - x1,
                    y2 - y1
                )
                painter.drawRect(rect)

            if self.drawing_enabled:
                for px, py in self._annotation_frame_points(ann):
                    handle_rect = QRect(
                        int(video_rect.left() + px * scale_x) - self.resize_handle_size // 2,
                        int(video_rect.top() + py * scale_y) - self.resize_handle_size // 2,
                        self.resize_handle_size,
                        self.resize_handle_size,
                    )
                    painter.fillRect(handle_rect, QColor(Qt.GlobalColor.white))
                    painter.setPen(QPen(color, 2))
                    painter.drawRect(handle_rect)

            font = painter.font()
            font.setPixelSize(20)
            painter.setFont(font)
            text_x = video_rect.left() + x1
            text_y = video_rect.top() + max(video_rect.top(), y1 - 5)
            text_width = painter.fontMetrics().horizontalAdvance(ann["class"]) + 10
            text_height = painter.fontMetrics().height()
            text_rect = QRect(text_x - 5, max(0, text_y - 20),
                            text_width, text_height)

            # === AUTO-HIDE: Verificar se mouse está sobre a label ===
            hide_label = False
            if self.mouse_pos is not None and text_rect.contains(self.mouse_pos):
                hide_label = True

            if not hide_label:
                # === LABEL SEMI-TRANSPARENTE (fundo + texto + contorno) ===
                # Fundo com alpha reduzido
                label_bg = QColor(color)
                label_bg.setAlpha(60)
                painter.fillRect(text_rect, label_bg)

                # Texto branco semi-transparente
                text_color = QColor(Qt.GlobalColor.white)
                text_color.setAlpha(80)
                painter.setPen(QPen(text_color, 1))
                painter.drawText(text_x, text_y, ann["class"])

            delete_rect = QRect(
                rect.right() - self.delete_box_size - self.delete_box_offset,
                rect.top() + self.delete_box_offset,
                self.delete_box_size,
                self.delete_box_size
            )

            painter.fillRect(delete_rect, QColor(255, 80, 80, 200))
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            x1_del, y1_del = delete_rect.left() + 4, delete_rect.top() + 4
            x2_del, y2_del = delete_rect.right() - 4, delete_rect.bottom() - 4
            painter.drawLine(x1_del, y1_del, x2_del, y2_del)
            painter.drawLine(x1_del, y2_del, x2_del, y1_del)

            ann["delete_rect"] = delete_rect

        # Desenhar caixa temporária
        if self.drawing and self.drawing_enabled:
            painter.setPen(QPen(self.drawing_color, 4, Qt.PenStyle.DashLine))

            if self.obb_annotation_enabled:
                preview_point = (
                    self.obb_edge_end
                    if self.obb_drawing_stage == 1
                    else self.obb_preview_point
                )
                corners = self._obb_preview_corners(preview_point)
                if corners:
                    painter.drawPolygon(QPolygonF([
                        QPointF(video_rect.left() + p.x() * video_rect.width(),
                                video_rect.top() + p.y() * video_rect.height())
                        for p in corners
                    ]))
                elif self.obb_drawing_stage == 1:
                    point = QPointF(
                        video_rect.left() + self.obb_edge_start.x() * video_rect.width(),
                        video_rect.top() + self.obb_edge_start.y() * video_rect.height(),
                    )
                    painter.drawPoint(point)
            else:
                x1 = int(self.start_point.x() * video_rect.width())
                y1 = int(self.start_point.y() * video_rect.height())
                x2 = int(self.end_point.x() * video_rect.width())
                y2 = int(self.end_point.y() * video_rect.height())

                rect = QRect(
                    video_rect.left() + min(x1, x2),
                    video_rect.top() + min(y1, y2),
                    abs(x2 - x1),
                    abs(y2 - y1)
                )
                painter.drawRect(rect)

        self._draw_exemplar_boxes(painter, video_rect)
        self._draw_sam_prompt_points(painter, video_rect)
        painter.end()

    def _draw_sam_prompt_points(self, painter, video_rect):
        if not self.sam_refinement_points:
            return

        original_width, original_height = self._get_displayed_frame_dimensions()
        if not original_width or not original_height:
            return

        for x, y, label in self.sam_refinement_points:
            point = QPointF(
                video_rect.left() + x * video_rect.width() / original_width,
                video_rect.top() + y * video_rect.height() / original_height,
            )
            color = QColor(50, 230, 90) if label == 1 else QColor(255, 65, 65)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 220), 4))
            painter.drawEllipse(point, 8, 8)
            painter.setPen(QPen(color, 3))
            painter.drawEllipse(point, 8, 8)
            if label == 1:
                painter.drawLine(
                    QPointF(point.x() - 4, point.y()),
                    QPointF(point.x() + 4, point.y()),
                )
                painter.drawLine(
                    QPointF(point.x(), point.y() - 4),
                    QPointF(point.x(), point.y() + 4),
                )
            else:
                painter.drawLine(
                    QPointF(point.x() - 4, point.y() - 4),
                    QPointF(point.x() + 4, point.y() + 4),
                )
                painter.drawLine(
                    QPointF(point.x() - 4, point.y() + 4),
                    QPointF(point.x() + 4, point.y() - 4),
                )

    def _draw_preview_mask(self, painter, video_rect):
        if self.preview_mask is None:
            return

        original_width, original_height = self._get_original_dimensions()

        # SAM retorna probabilidades (float 0-1), aplicar threshold para binarizar
        mask_binary = (self.preview_mask > 0.5).astype(np.uint8)

        mask_resized = cv2.resize(
            mask_binary,
            (video_rect.width(), video_rect.height()),
            interpolation=cv2.INTER_NEAREST
        )

        overlay = QImage(video_rect.width(), video_rect.height(), QImage.Format.Format_ARGB32)
        overlay.fill(Qt.GlobalColor.transparent)

        color = self.preview_mask_color
        border_color = self.preview_mask_border

        for y in range(mask_resized.shape[0]):
            for x in range(mask_resized.shape[1]):
                if mask_resized[y, x] > 0:
                    overlay.setPixelColor(x, y, color)

        painter.drawImage(video_rect.topLeft(), overlay)

        try:
            contours, _ = cv2.findContours(
                mask_resized,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            painter.setPen(QPen(border_color, 2, Qt.PenStyle.SolidLine))
            for contour in contours:
                points = [QPointF(
                    video_rect.left() + int(pt[0][0]),
                    video_rect.top() + int(pt[0][1])
                ) for pt in contour]
                if len(points) > 2:
                    painter.drawPolygon(QPolygonF(points))
        except:
            pass

        painter.setPen(QPen(border_color, 1))
        font = painter.font()
        font.setPixelSize(14)
        font.setBold(True)
        painter.setFont(font)
        texts = getattr(self.window(), "texts", {})
        painter.drawText(
            video_rect.left() + 10,
            video_rect.top() + 25,
            texts.get(
                "sam_preview_help",
                "Left: positive | Right: negative | Enter: confirm | Esc: cancel",
            ),
        )

    def _draw_confirmed_mask(self, painter, video_rect, mask_data):
        mask = mask_data.get("mask")
        if mask is None:
            return

        class_name = mask_data.get("class", "unknown")
        hue = hash(class_name) % 360
        import colorsys
        rgb = colorsys.hsv_to_rgb(hue/360, 0.8, 0.9)
        color = QColor(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255), 100)
        border_color = QColor(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255), 220)

        # Converter para uint8 se necessário (cv2.resize não aceita bool)
        if mask.dtype == np.float32 or mask.dtype == np.float64:
            mask = (mask > 0.5).astype(np.uint8)
        elif mask.dtype == bool:
            mask = mask.astype(np.uint8)

        mask_resized = cv2.resize(
            mask,
            (video_rect.width(), video_rect.height()),
            interpolation=cv2.INTER_NEAREST
        )

        overlay_pixels = np.zeros(
            (video_rect.height(), video_rect.width(), 4), dtype=np.uint8
        )
        overlay_pixels[mask_resized > 0] = (
            color.red(), color.green(), color.blue(), color.alpha()
        )
        overlay = QImage(
            overlay_pixels.data,
            video_rect.width(),
            video_rect.height(),
            overlay_pixels.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()

        painter.drawImage(video_rect.topLeft(), overlay)

        try:
            contours, _ = cv2.findContours(
                mask_resized,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            painter.setPen(QPen(border_color, 2))
            for contour in contours:
                points = [QPointF(
                    video_rect.left() + int(pt[0][0]),
                    video_rect.top() + int(pt[0][1])
                ) for pt in contour]
                if len(points) > 2:
                    painter.drawPolygon(QPolygonF(points))
        except:
            pass

        label = f"{class_name} (SAM)"
        painter.setPen(QPen(border_color, 1))
        font = painter.font()
        font.setPixelSize(12)
        painter.setFont(font)

        ys, xs = np.where(mask_resized > 0)
        if len(xs) > 0:
            cx = int(np.mean(xs)) + video_rect.left()
            cy = int(np.mean(ys)) + video_rect.top()
            painter.drawText(cx - 30, cy, label)

            # ===== NOVO: X de delete no canto superior direito da máscara =====
            x1_px = int(np.min(xs))
            y1_px = int(np.min(ys))
            x2_px = int(np.max(xs))

            delete_rect = QRect(
                video_rect.left() + x2_px - self.delete_box_size - self.delete_box_offset,
                video_rect.top() + y1_px + self.delete_box_offset,
                self.delete_box_size,
                self.delete_box_size
            )
            painter.fillRect(delete_rect, QColor(255, 80, 80, 220))
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            dx1, dy1 = delete_rect.left() + 4, delete_rect.top() + 4
            dx2, dy2 = delete_rect.right() - 4, delete_rect.bottom() - 4
            painter.drawLine(dx1, dy1, dx2, dy2)
            painter.drawLine(dx1, dy2, dx2, dy1)

            # Guarda o rect no dict para detecção de clique no mousePressEvent
            mask_data["delete_rect"] = delete_rect

    def get_frame_coordinates(self, pos):
        video_rect = self.get_video_rect()
        if not video_rect or video_rect.width() == 0 or video_rect.height() == 0:
            return None

        rel_pos = pos - video_rect.topLeft()
        original_width, original_height = self._get_original_dimensions()
        frame_x = int(rel_pos.x() * (original_width / video_rect.width()))
        frame_y = int(rel_pos.y() * (original_height / video_rect.height()))
        return frame_x, frame_y
    
    def _save_frame_labels_to_disk(self, frame_num):
        """Regrava o arquivo .txt do frame no disco após delete.
        Suporta tanto bbox (detection) quanto segmentação (polygon)."""
        main_window = self.window()
        
        if not getattr(main_window, 'dataset_mode', False):
            return
        if not hasattr(main_window, 'dataset_frames') or not main_window.dataset_frames:
            return
        
        # Encontrar o arquivo de imagem correspondente a este frame_num
        img_path = None
        for path, orig_num, d_idx in main_window.dataset_frames:
            if d_idx == frame_num:
                img_path = Path(path)
                break
        
        if img_path is None:
            return
        
        split = img_path.parent.name if img_path.parent.name in ('train', 'val') else 'train'
        dataset_root = img_path.parent.parent.parent
        
        # Carregar class_id mapping do dataset.yaml
        yaml_path = dataset_root / "dataset.yaml"
        class_to_id = {}
        if yaml_path.exists():
            try:
                import yaml
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                if data and 'names' in data:
                    names = data['names']
                    if isinstance(names, dict):
                        for k, v in names.items():
                            class_to_id[str(v)] = int(k)
                    elif isinstance(names, list):
                        for idx, name in enumerate(names):
                            class_to_id[str(name)] = idx
            except:
                pass
        
        # Fallback: construir do model + custom_classes
        if not class_to_id and main_window.model:
            for idx, name in main_window.model.names.items():
                class_to_id[str(name)] = int(idx)
        for cls in getattr(main_window, 'custom_classes', []):
            if cls not in class_to_id:
                class_to_id[cls] = len(class_to_id)
        
        ow, oh = self.original_width, self.original_height
        if not ow or not oh:
            _img = cv2.imread(str(img_path))
            if _img is not None:
                oh, ow = _img.shape[:2]
            else:
                ow, oh = 640, 480
        
        # Separar anotações por tipo
        frame_anns = self.frame_annotations.get(frame_num, [])
        bbox_anns = [a for a in frame_anns if a.get("type") != "segmentation"]
        seg_anns = [a for a in frame_anns if a.get("type") == "segmentation"]
        
        # Também verificar confirmed_masks
        mask_anns = self.confirmed_masks.get(frame_num, [])
        
        # === SALVAR BBOX (detection) ===
        labels_dir = dataset_root / "labels" / split
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        lines_bbox = []
        for ann in bbox_anns:
            cls_name = ann.get("class", "unknown")
            class_id = class_to_id.get(cls_name, hash(cls_name) % 1000)

            points = ann.get("obb_points")
            is_obb = (
                getattr(main_window, "obb_mode", False)
                or bool(points)
                or ann.get("type") == "obb"
            )
            if is_obb:
                if not points:
                    x1, y1, x2, y2 = ann["x1"], ann["y1"], ann["x2"], ann["y2"]
                    points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                coords = " ".join(
                    f"{min(1.0, max(0.0, float(value) / dimension)):.6f}"
                    for point in points
                    for value, dimension in ((point[0], ow), (point[1], oh))
                )
                lines_bbox.append(f"{class_id} {coords}")
                continue

            x1, y1, x2, y2 = ann["x1"], ann["y1"], ann["x2"], ann["y2"]
            x_center = ((x1 + x2) / 2) / ow
            y_center = ((y1 + y2) / 2) / oh
            bw = (x2 - x1) / ow
            bh = (y2 - y1) / oh
            
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            
            lines_bbox.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")
        
        # === SALVAR SEGMENTAÇÃO (polygon) ===
        # Segmentações podem estar em frame_annotations (type=segmentation) ou confirmed_masks
        lines_seg = []
        # Anotações importadas ficam em frame_annotations E confirmed_masks:
        # deduplica por bbox_id para não gravar a mesma linha duas vezes.
        all_seg, _seen = [], set()
        for _a in seg_anns + mask_anns:
            _id = _a.get("bbox_id") or id(_a)
            if _id in _seen:
                continue
            _seen.add(_id)
            all_seg.append(_a)
        
        for ann in all_seg:
            cls_name = ann.get("class", "unknown")
            class_id = class_to_id.get(cls_name, hash(cls_name) % 1000)
            
            # polygon = [(x, y), ...] em pixels -> YOLO-seg: x/w y/h normalizados
            if "polygon" in ann and ann["polygon"]:
                coords = " ".join(
                    f"{min(1.0, max(0.0, float(px) / ow)):.6f} "
                    f"{min(1.0, max(0.0, float(py) / oh)):.6f}"
                    for px, py in ann["polygon"]
                )
                lines_seg.append(f"{class_id} {coords}")
            elif "mask" in ann and ann["mask"] is not None:
                # Extrair contorno da máscara binária
                try:
                    mask = ann["mask"]
                    if mask.dtype != np.uint8:
                        mask = (mask > 0.5).astype(np.uint8)
                    mh, mw = mask.shape[:2]  # contorno está em pixels da máscara
                    
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        # Pegar maior contorno
                        largest = max(contours, key=cv2.contourArea)
                        # Simplificar com approxPolyDP para reduzir pontos
                        epsilon = 0.005 * cv2.arcLength(largest, True)
                        approx = cv2.approxPolyDP(largest, epsilon, True)
                        
                        # Normalizar e formatar
                        coords = []
                        for pt in approx:
                            nx = pt[0][0] / mw
                            ny = pt[0][1] / mh
                            coords.append(f"{nx:.6f}")
                            coords.append(f"{ny:.6f}")
                        
                        lines_seg.append(f"{class_id} " + " ".join(coords))
                except:
                    pass
        
        # === ESCREVER ARQUIVOS ===
        # Detection label (sempre em labels/train ou labels/val)
        if lines_bbox:
            with open(label_path, 'w') as f:
                for line in sorted(lines_bbox):
                    f.write(line + "\n")
        elif label_path.exists():
            label_path.unlink()
        
        # Segmentation label (em labels-seg/train ou labels-seg/val, ou mesmo arquivo com formato diferente)
        all_lines = lines_bbox + lines_seg
        if all_lines:
            with open(label_path, 'w') as f:
                for line in sorted(all_lines):
                    f.write(line + "\n")
        elif label_path.exists():
            label_path.unlink()

    def remove_annotation_from_display(self, bbox_id: str):
        self.active_annotations = [
            a for a in self.active_annotations
            if a.get('bbox_id') != bbox_id
        ]
        self.update()

    def remove_annotation_by_id(self, bbox_id: str, remove_from_history=True):
        self.active_annotations = [
            a for a in self.active_annotations
            if a.get('bbox_id') != bbox_id
        ]

        if remove_from_history:
            frame = self.current_frame_num
            if frame in self.frame_annotations:
                self.frame_annotations[frame] = [
                    a for a in self.frame_annotations[frame]
                    if a.get('bbox_id') != bbox_id
                ]
                if not self.frame_annotations[frame]:
                    del self.frame_annotations[frame]

        # Também limpar confirmed_masks
        if hasattr(self, 'confirmed_masks'):
            frame = self.current_frame_num
            if frame in self.confirmed_masks:
                self.confirmed_masks[frame] = [
                    m for m in self.confirmed_masks[frame]
                    if m.get('bbox_id') != bbox_id
                ]

        self.update()