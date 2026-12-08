"""Official LHM head selection/cropping on original RGB, with versioned receipts.

Adapts LHM/utils/face_detector.py (Xuangeng Chu; based on Orest Kupyn) and
runners/infer/human_lrm.py at upstream 4f88aaeb3629249fbbddb4d0784a06962d9e1338.
Use native preprocessing, NMS and square expansion; retain confidence before
that public API discards it. Handle its known undefined image_key no-face path
explicitly, without swallowing unrelated inference errors.
"""
import hashlib
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .provenance import file_sha256

OFFICIAL_HEAD = 'official-original-rgb-head-v1'
LEGACY_HEAD = 'legacy-upper-center-v1'


def detect_head(native, detector, rgb):
    """Match VGGHeadDetector.forward/detect_face, returning expanded pixel bounds."""
    # Caller may be inside BF16 identity reconstruction. Official head detection
    # runs in FP32 before reconstruction; never inherit that autocast context.
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(detector._device).float()
        image, padding, scale = detector._preprocess(image)
        boxes, scores, params = detector.model(image)
        boxes, scores, _ = native.nms(boxes, scores, params, confidence_threshold=.5)
        result = dict(valid=False, confidence=0., bbox=None, reason='no_head')
        if not len(boxes):
            return result
        index = ((boxes[:, 3]-boxes[:, 1]) * (boxes[:, 2]-boxes[:, 0])).argmax().long()
        box = boxes[index].clone()
        result['confidence'] = float(scores[index])
        if box[0] < 5 and box[1] < 5 and box[2] > 635 and box[3] > 635:
            result['reason'] = 'full_canvas_detection'
            return result
        box = box.clip(0, detector.image_size)
        box[[0, 2]] -= padding[0]
        box[[1, 3]] -= padding[1]
        box /= scale
        box = box.clip(0, detector.image_size / scale)
        bounds = native.expand_bbox(box, scale=1.65).long().cpu().tolist()
        return dict(valid=True, confidence=float(scores[index]), bbox=bounds, reason=None)


def crop_head(rgb, detection):
    """Official integer slicing then INTER_AREA to 112 square; black if no head.

    Deliberately do not clamp the expanded bbox or change slicing semantics:
    the upstream runner slices original RGB using these integer coordinates.
    """
    if detection['valid']:
        x0, y0, x1, y1 = detection['bbox']
        crop = rgb[y0:y1, x0:x1]
        if crop.size:
            return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), detection
        detection = dict(detection, valid=False, reason='empty_expanded_crop')
    return np.zeros((112, 112, 3), dtype=np.uint8), detection


class OfficialLHMHead:
    def __init__(self, work, directory, precomputed=None):
        # NativeReconstruction has already selected the pinned LHM module path.
        from LHM.utils import face_detector as native
        self.native = native
        source = Path(work)/'references/LHM/LHM/utils/face_detector.py'
        if Path(native.__file__).resolve() != source.resolve():
            raise ValueError('Head detector import does not match selected LHM source')
        weights = Path(work)/'assets/lunav2/pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd'
        self.identity = dict(mode=OFFICIAL_HEAD, detector_sha256=file_sha256(weights),
            detector_source_sha256=file_sha256(source), implementation_sha256=file_sha256(__file__),
            input='original RGB, no segmentation compositing', precision='float32',
            selection='largest-area head after confidence0.5/NMS0.5', expansion=1.65,
            crop='upstream integer square bounds and slicing', size=[112,112],
            interpolation='cv2.INTER_AREA', no_head='black 112-square; restoration is a separate experiment setting')
        self.version = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        self.weights = weights
        self.detector = None
        self.precomputed = None
        if precomputed is not None:
            precomputed = Path(precomputed)
            manifest = json.loads((precomputed/'complete.json').read_text())
            if not manifest.get('complete') or manifest.get('detector_version') != self.version:
                raise ValueError('Precomputed head index is incomplete or uses different preprocessing')
            self.precomputed = sqlite3.connect((precomputed/'heads.sqlite').as_uri()+'?mode=ro', uri=True)
        directory = Path(directory);directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory/'heads.sqlite', timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS detections (key TEXT PRIMARY KEY, result TEXT NOT NULL)')

    def load_detector(self):
        if self.detector is None:
            self.detector = self.native.VGGHeadDetector(str(self.weights), 'cuda').eval().requires_grad_(False)
        return self.detector

    def get(self, reference):
        path = reference.get('source_image_path')
        if path is None:
            raise ValueError('Official LHM head cropping requires source_image_path for original RGB')
        digest = file_sha256(path)
        if digest != reference['sources']['image']:
            raise ValueError('Original head source differs from verified reference image')
        with Image.open(path) as image:
            rgb = np.array(image.convert('RGB'))
        key = hashlib.sha256(json.dumps([self.version,digest]).encode()).hexdigest()
        row = self.db.execute('SELECT result FROM detections WHERE key=?',(key,)).fetchone()
        if row is None and self.precomputed is not None:
            row = self.precomputed.execute('SELECT result FROM detections WHERE key=?',(key,)).fetchone()
        detection = json.loads(row[0]) if row else detect_head(self.native, self.load_detector(), rgb)
        crop, detection = crop_head(rgb, detection)
        if not row:
            self.db.execute('INSERT OR REPLACE INTO detections VALUES (?,?)',(key,json.dumps(detection)))
            self.db.commit()
        receipt = dict(detection, key=key, source_sha256=digest, preprocessing=self.identity)
        # Same float64 division followed by float32 conversion as upstream runner.
        tensor = torch.from_numpy(crop/255.).float().permute(2,0,1)
        return tensor, receipt

    def close(self):
        self.db.close()
        if self.precomputed is not None:self.precomputed.close()
