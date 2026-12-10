from PyQt6.QtCore import QMutex, QMutexLocker, QThread, QWaitCondition, pyqtSignal
import numpy as np


class SAM3TextThread(QThread):
    results_ready = pyqtSignal(object, object, object, int, str, str)
    error = pyqtSignal(str)

    def __init__(self, model_path, device, parent=None):
        super().__init__(parent)
        self.model_path = str(model_path)
        self.device = device
        self.running = True
        self._pending_request = None
        self._mutex = QMutex()
        self._condition = QWaitCondition()

    def set_request(self, frame, frame_num, prompt, class_name, bboxes=None):
        """Texto (`prompt`) ou exemplos visuais (`bboxes`, xyxy em pixels do frame).
        Se `bboxes` for dado, ele tem prioridade sobre o texto."""
        with QMutexLocker(self._mutex):
            self._pending_request = (
                frame.copy(), int(frame_num), prompt, class_name,
                [list(map(float, b)) for b in bboxes] if bboxes else None,
            )
            self._condition.wakeOne()

    def stop(self):
        with QMutexLocker(self._mutex):
            self.running = False
            self._condition.wakeOne()
        self.wait()

    def run(self):
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor

            predictor = SAM3SemanticPredictor(overrides={
                "model": self.model_path,
                "task": "segment",
                "mode": "predict",
                "device": self.device,
                "conf": 0.25,
                "verbose": False,
            })
            predictor.setup_model()
        except Exception as error:
            self.error.emit(str(error))
            return

        while True:
            with QMutexLocker(self._mutex):
                while self._pending_request is None and self.running:
                    self._condition.wait(self._mutex)

                if not self.running:
                    break

                frame, frame_num, prompt, class_name, bboxes = self._pending_request
                self._pending_request = None

            try:
                predictor.set_image(frame)
                if bboxes:
                    results = predictor(bboxes=bboxes)
                else:
                    results = predictor(text=[prompt])
                if not results or results[0].masks is None:
                    self.results_ready.emit(
                        np.empty((0, *frame.shape[:2]), dtype=np.uint8),
                        np.empty((0,), dtype=np.float32),
                        frame,
                        frame_num,
                        prompt,
                        class_name,
                    )
                    continue

                masks = results[0].masks.data
                if hasattr(masks, "detach"):
                    masks = masks.detach().cpu().numpy()
                else:
                    masks = np.asarray(masks)

                boxes = results[0].boxes
                scores = boxes.conf
                if hasattr(scores, "detach"):
                    scores = scores.detach().cpu().numpy()
                else:
                    scores = np.asarray(scores)

                self.results_ready.emit(
                    masks, scores, frame, frame_num, prompt, class_name
                )
            except Exception as error:
                self.error.emit(str(error))