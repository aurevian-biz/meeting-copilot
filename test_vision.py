#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 meeting-copilot contributors

"""test_vision.py — pure-logic unit tests for "take a look at the screen"

No capture card, no OCR engine: only intent detection, redaction, context assembly,
frame fingerprinting, and look()'s "all black means no signal" guard.
"""

import collections
import os
import sys
import time
import types
import unittest

import numpy as np

import vision as vx


# ---------------------------------------------------------------- fake cv2
class _FakeCapture:
    """Fake capture card. Global state lives in class attributes so "opened only once" is trivial to assert."""

    instances = 0
    reads = 0
    released = 0
    dark_until = 0      # first N reads return all black (simulates MS2109 warm-up black frames)
    fail_next = 0       # next N reads fail (simulates the dock dropping out)

    def __init__(self, dev=None, api=None):
        type(self).instances += 1

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def read(self):
        cls = type(self)
        cls.reads += 1
        if cls.fail_next > 0:
            cls.fail_next -= 1
            return False, None
        if cls.reads <= cls.dark_until:
            return True, np.zeros((8, 8, 3), dtype=np.uint8)
        return True, np.full((8, 8, 3), 120, dtype=np.uint8)

    def release(self):
        type(self).released += 1


def _fake_cv2():
    m = types.ModuleType("cv2")
    m.CAP_V4L2 = 200
    m.CAP_PROP_FOURCC = 6
    m.CAP_PROP_FRAME_WIDTH = 3
    m.CAP_PROP_FRAME_HEIGHT = 4
    m.CAP_PROP_FPS = 5
    m.CAP_PROP_BUFFERSIZE = 38
    m.INTER_AREA = 3
    m.VideoWriter_fourcc = lambda *a: 0
    m.VideoCapture = _FakeCapture
    return m


class TestCaptureReuse(unittest.TestCase):
    """Persistent capture: warm-up is paid only once, dropouts self-heal, idle time can release the device."""

    def setUp(self):
        self._real = sys.modules.get("cv2")
        sys.modules["cv2"] = _fake_cv2()
        _FakeCapture.instances = 0
        _FakeCapture.reads = 0
        _FakeCapture.released = 0
        _FakeCapture.dark_until = 0
        _FakeCapture.fail_next = 0

    def tearDown(self):
        if self._real is None:
            sys.modules.pop("cv2", None)
        else:
            sys.modules["cv2"] = self._real

    def test_warmup_paid_once(self):
        v = vx.Vision(warmup=40, keep_open=True)
        v.grab()
        after_first = _FakeCapture.reads
        v.grab()
        v.grab()
        self.assertEqual(_FakeCapture.instances, 1, "只打开一次设备")
        self.assertEqual(v._cap.warmups, 1, "预热只做一轮")
        self.assertEqual(after_first, 40 + 2, "首次 = 40 帧预热 + 2 帧取新")
        self.assertEqual(_FakeCapture.reads, 40 + 6, "后续每次只读 2 帧")

    def test_reconnect_after_dropout(self):
        v = vx.Vision(warmup=40)
        v.grab()
        _FakeCapture.fail_next = 2          # exactly eats the 2 frames of this grab
        frame = v.grab()                    # should reopen once automatically and succeed
        self.assertIsNotNone(frame)
        self.assertEqual(_FakeCapture.instances, 2, "掉线后重开了一次")
        self.assertEqual(v._cap.reconnects, 1)

    def test_keep_open_false_reopens(self):
        v = vx.Vision(warmup=40, keep_open=False)
        v.grab()
        v.grab()
        self.assertEqual(_FakeCapture.instances, 2, "每次取帧都重开（旧行为）")
        self.assertEqual(v._cap.warmups, 2)

    def test_idle_release(self):
        v = vx.Vision(warmup=40, idle_release=0.01)
        v.grab()
        time.sleep(0.05)
        v.grab()
        self.assertEqual(_FakeCapture.instances, 2, "闲置超时后重新打开")

    def test_blank_rewarms_then_recovers(self):
        v = vx.Vision(warmup=40, cache_ttl=0)
        _FakeCapture.dark_until = 40 + 2     # the first grab lands right inside a round of black frames
        v._ocr = lambda img: {"text": "字", "lines": 1, "score": 0.9,  # type: ignore
                              "ocr_s": 0.1, "truncated": False}
        out = v.look(force=True)
        self.assertTrue(out["ok"], f"重预热后应拿到正常画面：{out}")
        self.assertEqual(v._cap.warmups, 2, "全黑时补了一轮预热")

    def test_still_blank_reports_blank(self):
        v = vx.Vision(warmup=40)
        _FakeCapture.dark_until = 10 ** 9    # always black
        out = v.look(force=True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "blank")
        self.assertEqual(v.errors, 1)


class TestBlankJudge(unittest.TestCase):
    """No-signal criterion: real hardware looks "dark and flat", not pure black."""

    def test_real_device_nosignal_frame(self):
        # measured values: no-signal frame mean=7.0 / std=1.5; the old criterion mean<3 never matched
        frame = np.random.normal(7.0, 1.5, (1080, 1920, 3)).clip(0, 255).astype(np.uint8)
        self.assertLess(abs(float(frame.mean()) - 7.0), 1.0)   # clipping at 0 skews the mean a little
        self.assertTrue(vx.Vision._is_blank(frame))

    def test_pure_black(self):
        self.assertTrue(vx.Vision._is_blank(np.zeros((1080, 1920, 3), np.uint8)))

    def test_dark_theme_is_not_blank(self):
        # dark-themed IDE: low mean but texture is there, std in the teens, must not be judged no-signal
        frame = np.random.randint(0, 70, (1080, 1920, 3)).astype(np.uint8)
        self.assertGreater(float(frame.std()), 6.0)
        self.assertFalse(vx.Vision._is_blank(frame))


class TestLookIntent(unittest.TestCase):
    def test_hits(self):
        for s in ("看看屏幕上写的是什么", "你看一眼这个", "画面上有什么",
                  "这是什么", "屏幕上是啥", "帮我读一下这里的字",
                  "你看得见吗", "你能看到吗"):
            self.assertTrue(vx.is_look_intent(s), s)

    def test_misses(self):
        # everyday conversation must not be mistaken for "wants to look at the screen"
        for s in ("今天天气怎么样", "帮我算一下三加五", "你好",
                  "明天几点开会", "把音量调小一点"):
            self.assertFalse(vx.is_look_intent(s), s)

    def test_empty(self):
        self.assertFalse(vx.is_look_intent(""))
        self.assertFalse(vx.is_look_intent(None))  # type: ignore[arg-type]


class TestRedact(unittest.TestCase):
    def test_long_key(self):
        out, n = vx.redact("token是 " + "a1b2c3d4" * 5)
        self.assertGreaterEqual(n, 1)
        self.assertIn("***", out)
        self.assertNotIn("a1b2c3d4a1b2c3d4", out)

    def test_sk_key_keeps_prefix(self):
        out, n = vx.redact("sk-testonly")
        self.assertEqual(n, 1)
        self.assertIn("sk-***", out)

    def test_phone_masked(self):
        out, _ = vx.redact("电话 13812345678")
        self.assertIn("138****5678", out)
        self.assertNotIn("13812345678", out)

    def test_plain_text_untouched(self):
        s = "基本設計書 1. 目的 本書は業務システムの刷新に伴う方針を定める。"
        out, n = vx.redact(s)
        self.assertEqual(n, 0)
        self.assertEqual(out, s)


class TestFormatContext(unittest.TestCase):
    def test_wraps_lines(self):
        ctx = vx.format_context({"text": "第一行\n\n第二行\n"})
        self.assertTrue(ctx.startswith("[屏幕文字]"))
        self.assertIn("第一行", ctx)
        self.assertIn("第二行", ctx)
        self.assertNotIn("\n\n", ctx)          # empty lines are dropped
        self.assertTrue(ctx.endswith("[/屏幕文字]"))

    def test_empty(self):
        self.assertEqual(vx.format_context({"text": ""}), "")
        self.assertEqual(vx.format_context({}), "")
        self.assertEqual(vx.format_context(None), "")  # type: ignore[arg-type]

    def test_truncates_lines(self):
        ctx = vx.format_context({"text": "\n".join(f"L{i}" for i in range(100))},
                                max_lines=10)
        self.assertIn("L9", ctx)
        self.assertNotIn("L10\n", ctx)


class TestOcrThreads(unittest.TestCase):
    """The OCR thread count has to be passed down explicitly.

    Pitfall we hit: onnxruntime eats every core by default; on a 12-core machine 12 threads
    measured 9.10s versus 4.36s with an explicit 8 threads — oversubscription cut the speed in
    half. So this pins down that "the parameter really reaches the engine".
    """

    def setUp(self):
        self._real = sys.modules.get("rapidocr_onnxruntime")
        self.got: list[dict] = []

    def tearDown(self):
        if self._real is None:
            sys.modules.pop("rapidocr_onnxruntime", None)
        else:
            sys.modules["rapidocr_onnxruntime"] = self._real

    def _install(self, accepts_threads: bool):
        got = self.got

        if accepts_threads:
            class Fake:      # new signature: accepts intra_op_num_threads
                def __init__(self, intra_op_num_threads=None):
                    got.append({"intra_op_num_threads": intra_op_num_threads})

                def __call__(self, _img):
                    return [], 0.0
        else:
            class Fake:      # type: ignore[no-redef]  old signature: does not accept it, passing it raises TypeError
                def __init__(self):
                    got.append({})

                def __call__(self, _img):
                    return [], 0.0

        m = types.ModuleType("rapidocr_onnxruntime")
        m.RapidOCR = Fake
        sys.modules["rapidocr_onnxruntime"] = m

    def test_threads_passed_through(self):
        self._install(accepts_threads=True)
        v = vx.Vision(dev="", ocr_threads=6)
        v._ocr_engine()
        self.assertEqual(self.got, [{"intra_op_num_threads": 6}])

    def test_default_is_not_auto(self):
        """The default must be a hard-coded 8, never 0/None (which is the same as letting onnxruntime eat every core)."""
        v = vx.Vision(dev="")
        self.assertEqual(v.ocr_threads, vx.OCR_THREADS)
        self.assertGreater(v.ocr_threads, 0)

    def test_old_version_falls_back(self):
        """Old versions reject this parameter: fall back to the default constructor instead of raising and disabling "look at screen" entirely."""
        self._install(accepts_threads=False)
        v = vx.Vision(dev="", ocr_threads=6)
        self.assertIsNotNone(v._ocr_engine())      # did not blow up
        self.assertEqual(self.got, [{}])           # engine built with the no-arg constructor


class TestTrtFallback(unittest.TestCase):
    """TensorRT is a bonus, and under no circumstance may it make "look at screen" unusable as a whole.

    On real devices an engine goes stale after a JetPack switch or a TRT upgrade, and it may be
    copied over from another machine, so "bad engine → silent fallback to CPU" must be covered by a test.
    """

    def setUp(self):
        self._real = sys.modules.get("rapidocr_onnxruntime")
        self._tmp: list[str] = []

    def tearDown(self):
        for p in self._tmp:
            try:
                os.unlink(p)
            except OSError:
                pass
        if self._real is None:
            sys.modules.pop("rapidocr_onnxruntime", None)
        else:
            sys.modules["rapidocr_onnxruntime"] = self._real

    def _install_fake_ocr(self):
        class FakeRec:
            session = None

        class Fake:
            def __init__(self, **_kw):
                self.text_rec = FakeRec()

        m = types.ModuleType("rapidocr_onnxruntime")
        m.RapidOCR = Fake
        sys.modules["rapidocr_onnxruntime"] = m

    def test_missing_engine_keeps_cpu(self):
        self._install_fake_ocr()
        v = vx.Vision(dev="", trt_engine="/nonexistent/rec.engine")
        self.assertIsNotNone(v._ocr_engine())      # the engine is still built
        self.assertIsNone(v.trt_status())          # but there is no TRT
        self.assertIn("不存在", v.trt_note)

    def test_broken_engine_falls_back(self):
        self._install_fake_ocr()
        import tempfile
        f = tempfile.NamedTemporaryFile(suffix=".engine", delete=False)
        f.write(b"not a tensorrt engine")
        f.close()
        self._tmp.append(f.name)

        v = vx.Vision(dev="", trt_engine=f.name)
        self.assertIsNotNone(v._ocr_engine())
        self.assertIsNone(v.trt_status())
        self.assertNotEqual(v.trt_note, "ok")      # the failure reason is recorded, but nothing is raised

    def test_no_engine_means_pure_cpu(self):
        self._install_fake_ocr()
        v = vx.Vision(dev="")
        v._ocr_engine()
        self.assertIsNone(v.trt_status())
        self.assertEqual(v.trt_note, "")           # no config, no noise


class TestDhash(unittest.TestCase):
    def _frame(self, seed: int):
        rng = np.random.default_rng(seed)
        return (rng.random((108, 192, 3)) * 255).astype(np.uint8)

    def test_same_frame_same_hash(self):
        a = vx.Vision._dhash(self._frame(1))
        b = vx.Vision._dhash(self._frame(1).copy())
        self.assertEqual(a, b)

    def test_different_frame_differs(self):
        a = vx.Vision._dhash(self._frame(1))
        b = vx.Vision._dhash(self._frame(2))
        self.assertNotEqual(a, b)

    def test_gradient_not_absolute(self):
        """Brightening the whole image must not change the hash (dHash looks at gradients, not absolute values)."""
        img = self._frame(3)
        brighter = np.clip(img.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        # adding a constant saturates at 255 and flattens gradients there, so only require most bits to match
        h1, h2 = vx.Vision._dhash(img), vx.Vision._dhash(brighter)
        same = bin(h1 ^ h2).count("0")
        self.assertGreater(same, 200)


class TestLookGuards(unittest.TestCase):
    """The two guards in look(): an all-black frame is not a valid frame, and exceptions never reach the caller."""

    def test_blank_frame_rejected(self):
        v = vx.Vision()
        v.grab = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)  # type: ignore
        out = v.look(force=True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "blank")
        self.assertEqual(v.errors, 1)

    def test_grab_failure_is_soft(self):
        v = vx.Vision()

        def boom():
            raise vx.VisionError("设备被占用")

        v.grab = boom  # type: ignore
        out = v.look(force=True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "error")
        self.assertIn("设备被占用", out["message"])

    def test_ocr_result_cached(self):
        v = vx.Vision(cache_ttl=30.0)
        frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        frame[::40, :, :] = 30          # add some texture so all-white is not treated as an invalid frame
        v.grab = lambda: frame  # type: ignore
        v._ocr = lambda img: {"text": "屏幕上的字", "lines": 1, "score": 0.9,  # type: ignore
                              "ocr_s": 1.0, "truncated": False}
        first = v.look(force=True)
        self.assertTrue(first["ok"])
        self.assertFalse(first["cached"])
        second = v.look(force=False)      # same picture → cache hit
        self.assertTrue(second["cached"])
        third = v.look(force=True)        # force bypasses the cache
        self.assertFalse(third["cached"])


# ---------------------------------------------------------------- TRT buffer cache
class TrtBufferCacheTest(unittest.TestCase):
    """The device-buffer cache must stay bounded.

    Regression: it was keyed by exact input shape and nothing was ever freed. rec's input
    width follows the widest aspect ratio in a batch, so every new screen produced new
    shapes; a day of captions reached 245 shapes and 38 GB of cgroup kernel memory, which
    pushed the 35B model out of RAM and made translation fail silently.
    """

    @staticmethod
    def _session():
        import trt_rec
        s = trt_rec.TrtRecSession.__new__(trt_rec.TrtRecSession)
        s._mem = collections.OrderedDict()
        s.evicted = 0
        s.allocated = []
        s.freed = []

        class _RT:
            def cudaMalloc(_self, n):
                s.allocated.append(n)
                return (0, len(s.allocated))

            def cudaFree(_self, ptr):
                if ptr:
                    s.freed.append(ptr)
                return (0,)

        s._rt = _RT()
        return s

    def test_shape_cache_is_bounded(self):
        import trt_rec
        s = self._session()
        for w in range(1, 201):                      # 200 distinct shapes
            s._buffers((1, 3, 48, w), (1, w, 25))
        self.assertLessEqual(len(s._mem), trt_rec.MAX_SHAPES)
        self.assertEqual(s.evicted, 200 - trt_rec.MAX_SHAPES)
        # every evicted shape frees both of its buffers
        self.assertEqual(len(s.freed), 2 * (200 - trt_rec.MAX_SHAPES))

    def test_repeated_shape_is_not_reallocated(self):
        s = self._session()
        first = s._buffers((1, 3, 48, 320), (1, 320, 25))
        again = s._buffers((1, 3, 48, 320), (1, 320, 25))
        self.assertIs(first, again)
        self.assertEqual(len(s.allocated), 2)         # one in + one out, once

    def test_hit_refreshes_recency(self):
        import trt_rec
        s = self._session()
        hot = ((1, 3, 48, 320), (1, 320, 25))
        s._buffers(*hot)
        for w in range(1, trt_rec.MAX_SHAPES + 1):    # fill the cache, touching `hot` every round
            s._buffers(*hot)
            s._buffers((1, 3, 48, 1000 + w), (1, 1000 + w, 25))
        self.assertIn(hot, s._mem)                    # the recently used shape survived...
        self.assertEqual(s.evicted, 1)                # ...and the first cold shape paid for it


if __name__ == "__main__":
    unittest.main(verbosity=2)
