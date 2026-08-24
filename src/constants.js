// Class order is fixed by training. Changing it silently mislabels every
// detection while the app continues to "work". Do not reorder.
export const CLASS_NAMES = ['rust', 'miner', 'phoma', 'cercospora', 'healthy'];

export const INPUT_SIZE = 640;
export const NUM_ANCHORS = 8400;
export const NUM_COORDS = 4;
export const PAD_VALUE = 114;

export const CONF_THRESHOLD = 0.25;
export const IOU_THRESHOLD = 0.45;

const HF = 'https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12/resolve/main';

export const MODELS = {
  s: { name: 'YOLOv12-s', url: `${HF}/yolov12s.onnx`, bytes: 37272582, params: '9.23 M' },
  l: { name: 'YOLOv12-l', url: `${HF}/yolov12l.onnx`, bytes: 105853902, params: '26.34 M' },
};

// Stable colour per class for box rendering.
export const CLASS_COLORS = {
  rust: '#D2691E',
  miner: '#4A90D9',
  phoma: '#9B59B6',
  cercospora: '#E8B84B',
  healthy: '#2E9E5B',
};
