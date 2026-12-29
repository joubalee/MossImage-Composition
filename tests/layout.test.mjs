import test from "node:test";
import assert from "node:assert/strict";
import { configureEditorWidget, EDITOR_MIN_WIDTH, EDITOR_MIN_HEIGHT, fitCanvasSize } from "../web/layout.mjs";

test("composition is a growable ComfyUI row, never a fixed computeSize row", () => {
  // The installed ComfyUI frontend classifies a widget with computeSize
  // as fixed and one with computeLayoutSize as growable.
  const w = { type: "MOSS_COMPOSITION_EDITOR", computeLayoutSize: () => ({minWidth: 0, minHeight: 50, maxHeight: 640}) };
  configureEditorWidget(w);
  assert.equal(w.serialize, false);
  assert.equal(w.computeSize, undefined);
  assert.deepEqual(w.computeLayoutSize(), {minWidth: EDITOR_MIN_WIDTH, minHeight: EDITOR_MIN_HEIGHT});
  assert.equal(w.computeLayoutSize().maxHeight, undefined);
  w.hidden = true;
  assert.deepEqual(w.computeLayoutSize(), {minWidth: 0, minHeight: 0, maxHeight: 0});
});

test("growable sizing does not depend on content or current node size", () => {
  const w = {};
  configureEditorWidget(w);
  const small = w.computeLayoutSize({size: [600, 700]});
  const big = w.computeLayoutSize({size: [1000, 1400]});
  assert.deepEqual(small, big);
  assert.equal(big.minHeight, EDITOR_MIN_HEIGHT);
});

test("canvas fits independently of the node, both along width and height", () => {
  assert.deepEqual(fitCanvasSize(500, 250, 1024, 1024), [250, 250]);
  assert.deepEqual(fitCanvasSize(500, 400, 1024, 1024), [400, 400]);
  assert.deepEqual(fitCanvasSize(500, 1000, 1024, 1024), [500, 500]);
  assert.deepEqual(fitCanvasSize(500, 400, 1024, 2048), [200, 400]);
  assert.deepEqual(fitCanvasSize(300, 800, 1536, 1024), [300, 200]);
  assert.deepEqual(fitCanvasSize(500, 0, 1024, 1024), [0, 0]);
  assert.deepEqual(fitCanvasSize(500, 200, 0, 1024), [0, 0]);
});
