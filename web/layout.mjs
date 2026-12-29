/**
 * Keep the sizing contract separate from the editable composition state.
 * ComfyUI's widget layout treats computeSize() as a FIXED row and
 * computeLayoutSize() as a GROWABLE row. Do not implement computeSize()
 * on the editor widget: its height must be allocated by the graph.
 */
export const EDITOR_MIN_WIDTH = 540;
export const EDITOR_MIN_HEIGHT = 560;
export const DEFAULT_NODE_SIZE = [920, 790];

export function configureEditorWidget(widget) {
  widget.serialize = false;
  const nativeSizing = widget.computeLayoutSize?.bind(widget);
  widget.computeLayoutSize = (node) => {
    // Let the frontend retain its hidden-widget behavior.
    if (widget.hidden || widget.type === "hidden") {
      return { minWidth: 0, minHeight: 0, maxHeight: 0 };
    }
    const sizing = nativeSizing?.(node);
    // No maximum height: the editor fills all space allocated to this row.
    return {
      minWidth: Math.max(EDITOR_MIN_WIDTH, sizing?.minWidth ?? 0),
      minHeight: Math.max(EDITOR_MIN_HEIGHT, sizing?.minHeight ?? 0),
    };
  };
  return widget;
}

/** Fit an aspect-ratio-preserving canvas inside the board's content box. */
export function fitCanvasSize(width, height, imageWidth, imageHeight) {
  if (![width, height, imageWidth, imageHeight].every(n => Number.isFinite(n) && n > 0))
    return [0, 0];
  const ratio = imageWidth / imageHeight;
  const fittedWidth = Math.min(width, height * ratio);
  return [fittedWidth, fittedWidth / ratio];
}
