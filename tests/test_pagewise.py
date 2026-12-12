#!/usr/bin/env python3
"""Pagewise PDF routing tests: native text pages stay local, only scan pages
go to OCR, with original page order and numbering preserved.

These tests exercise the public `recognize()` interface and the `ocr --probe`
metadata contract. No OCR engine or network call is performed: engines are
replaced at their function boundary and a native-only page must never reach
one.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from pro.ledin.ocr import cli as ocr_cli
from pro.ledin.ocr import core as ocr


def fake_caps(**overrides):
    """A `Caps` look-alike without hardware/dependency detection."""
    caps = object.__new__(ocr.Caps)
    defaults = {
        "verbose": False,
        "bin_tesseract": "tesseract",
        "bin_pdftoppm": "/usr/bin/pdftoppm",
        "bin_pdftotext": "/usr/bin/pdftotext",
        "bin_pdfinfo": None,
        "bin_pdffonts": None,
        "bin_pdfimages": None,
        "bin_ocrmypdf": None,
        "has_pytesseract": False,
        "has_fitz": False,
        "has_cv2": False,
        "has_numpy": False,
        "has_pil": False,
        "has_easyocr": True,
        "has_openai": True,
        "has_paddleocr": True,
        "has_paddle": True,
        "has_paddlex_ocr": True,
    }
    defaults.update(overrides)
    for name, value in defaults.items():
        setattr(caps, name, value)
    return caps


def probe_with_routes(routes, *, status="ready", pages=None):
    """Build a probe result with explicit per-page routes.

    `routes` is a list of (page_number, "native"|"ocr") tuples.
    """
    page_routes = [
        {
            "page": page_number,
            "chars": 100 if route == "native" else 0,
            "route": route,
            "text_layer_rejected": False,
            "rasterized": route == "ocr",
            "reason": "usable text layer" if route == "native" else "scan page",
        }
        for page_number, route in routes
    ]
    native = [route["page"] for route in page_routes if route["route"] == "native"]
    ocr_pages = [route["page"] for route in page_routes if route["route"] == "ocr"]
    return {
        "status": status,
        "pages": pages if pages is not None else len(page_routes),
        "needs_ocr": bool(ocr_pages),
        "has_text_layer": bool(native),
        "text_layer_rejected": False,
        "page_routes": page_routes,
        "routing": {
            "pages": len(page_routes),
            "native_pages": native,
            "ocr_pages": ocr_pages,
            "counts": {
                "native": len(native),
                "ocr": len(ocr_pages),
                "pages": len(page_routes),
            },
        },
        "reason": "pagewise test probe",
    }


class SplitSelectedPages(unittest.TestCase):
    def test_image_goes_entirely_to_ocr(self):
        native, ocr_pages = ocr._split_selected_pages([1], None, "image")
        self.assertEqual(native, [])
        self.assertEqual(ocr_pages, [1])

    def test_routes_are_split_in_original_order(self):
        probe = probe_with_routes([(1, "native"), (2, "ocr"), (3, "native")])
        native, ocr_pages = ocr._split_selected_pages([1, 2, 3], probe, "pdf")
        self.assertEqual(native, [1, 3])
        self.assertEqual(ocr_pages, [2])

    def test_page_selection_limits_routes(self):
        probe = probe_with_routes([(1, "native"), (2, "ocr"), (3, "ocr")])
        native, ocr_pages = ocr._split_selected_pages([1, 2], probe, "pdf")
        self.assertEqual(native, [1])
        self.assertEqual(ocr_pages, [2])

    def test_probe_without_routes_falls_back_to_document_decision(self):
        native, ocr_pages = ocr._split_selected_pages(
            [1, 2], {"needs_ocr": True}, "pdf"
        )
        self.assertEqual(native, [])
        self.assertEqual(ocr_pages, [1, 2])

    def test_probe_without_routes_and_no_ocr_keeps_native(self):
        native, ocr_pages = ocr._split_selected_pages(
            [1, 2], {"needs_ocr": False}, "pdf"
        )
        self.assertEqual(native, [1, 2])
        self.assertEqual(ocr_pages, [])


class PageRouteDecision(unittest.TestCase):
    def decide_page(self, **overrides):
        signals = {
            "chars": 0,
            "readability": None,
            "image_coverage": None,
        }
        signals.update(overrides)
        return ocr._decide_page_route(
            1,
            signals["chars"],
            signals["readability"],
            signals["image_coverage"],
        )

    def readable(self):
        return ocr.text_readability(
            "Общий анализ крови. Гемоглобин 124 г/л, эритроциты 4.53."
        )

    def test_dense_readable_page_is_native(self):
        route = self.decide_page(chars=200, readability=self.readable())
        self.assertEqual(route["route"], ocr.ROUTE_NATIVE)

    def test_short_readable_cover_is_native(self):
        # A title-only cover is short but readable; it must stay local.
        cover = ocr.text_readability("Annual Report")
        route = self.decide_page(chars=13, readability=cover)
        self.assertEqual(route["route"], ocr.ROUTE_NATIVE)
        self.assertFalse(route["rasterized"])

    def test_short_readable_cover_with_logo_is_native(self):
        # Incidental logo art must not outweigh readable text on the page.
        cover = ocr.text_readability("Annual Report 2026")
        route = self.decide_page(
            chars=18, readability=cover, image_coverage=0.01
        )
        self.assertEqual(route["route"], ocr.ROUTE_NATIVE)

    def test_empty_page_with_dominant_raster_is_ocr_and_rasterized(self):
        route = self.decide_page(chars=0, image_coverage=1.0)
        self.assertEqual(route["route"], ocr.ROUTE_OCR)
        self.assertTrue(route["rasterized"])

    def test_empty_page_with_logo_only_is_ocr_but_not_rasterized(self):
        route = self.decide_page(chars=0, image_coverage=0.01)
        self.assertEqual(route["route"], ocr.ROUTE_OCR)
        self.assertFalse(route["rasterized"])

    def test_blank_or_vector_page_is_ocr_not_claimed_blank(self):
        # No text and no placed raster: could be blank or vector text. We route
        # to OCR but never claim it is blank.
        route = self.decide_page(chars=0, image_coverage=None)
        self.assertEqual(route["route"], ocr.ROUTE_OCR)
        self.assertFalse(route["rasterized"])
        self.assertIn("blank not proven", route["reason"])

    def test_dense_garbled_page_is_ocr_and_rejected(self):
        garbage = ocr.text_readability("D ! 9 *!1E (&%($*'++ & E ''$,),&% F")
        route = self.decide_page(chars=1200, readability=garbage)
        self.assertEqual(route["route"], ocr.ROUTE_OCR)
        self.assertTrue(route["text_layer_rejected"])

    def test_readable_page_with_full_page_raster_still_native(self):
        # A readable text layer wins even when the page also carries a scan-like
        # image; the text is usable, so it stays local.
        route = self.decide_page(
            chars=200, readability=self.readable(), image_coverage=1.0
        )
        self.assertEqual(route["route"], ocr.ROUTE_NATIVE)


class ProbeRoutingMetadata(unittest.TestCase):
    def test_decide_probe_emits_routes_and_needs_ocr_per_page(self):
        readable = ocr.text_readability(
            "Native prose page with real words that must stay local."
        )
        result = ocr.decide_probe({
            "encrypted": False,
            "median_chars": 50,
            "total_fonts": 1,
            "non_unicode_fonts": 0,
            "smask_count": 1,
            "readability": readable,
            "page_signals": [
                {"chars": 60, "readability": readable, "image_coverage": 0.0},
                {"chars": 0, "readability": None, "image_coverage": 1.0},
            ],
        })
        self.assertTrue(result["needs_ocr"])
        self.assertTrue(result["has_text_layer"])
        self.assertEqual(result["routing"]["native_pages"], [1])
        self.assertEqual(result["routing"]["ocr_pages"], [2])
        self.assertEqual([r["route"] for r in result["page_routes"]],
                         ["native", "ocr"])

    def test_all_native_document_needs_no_ocr(self):
        readable = ocr.text_readability(
            "Native prose page with real words that must stay local."
        )
        result = ocr.decide_probe({
            "encrypted": False,
            "median_chars": 60,
            "total_fonts": 1,
            "non_unicode_fonts": 0,
            "smask_count": 0,
            "readability": readable,
            "page_signals": [
                {"chars": 60, "readability": readable, "image_coverage": 0.0},
                {"chars": 70, "readability": readable, "image_coverage": 0.0},
            ],
        })
        self.assertFalse(result["needs_ocr"])
        self.assertEqual(result["routing"]["ocr_pages"], [])

    def test_encrypted_probe_has_no_routes(self):
        result = ocr.decide_probe({
            "encrypted": True,
            "median_chars": 500,
            "page_signals": [{"chars": 500}],
        })
        self.assertEqual(result["status"], "blocked")
        self.assertNotIn("page_routes", result)

    def test_image_probe_routes_to_ocr(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as source:
            result = ocr.probe_input(source.name, types.SimpleNamespace())
        self.assertEqual(result["routing"]["ocr_pages"], [1])
        self.assertEqual(result["page_routes"][0]["route"], "ocr")


class MixedDocumentRecognize(unittest.TestCase):
    """Text -> table -> scan ordering and 'no engine on native pages'."""

    def setUp(self):
        real = ocr.Caps()
        if not (real.bin_pdftotext and real.bin_pdftoppm and real.bin_tesseract):
            self.skipTest("pdftotext/pdftoppm/tesseract required for real PDFs")

    def caps(self):
        real = ocr.Caps()
        return fake_caps(
            bin_pdftotext=real.bin_pdftotext,
            bin_pdftoppm=real.bin_pdftoppm,
            bin_pdfinfo=real.bin_pdfinfo,
            bin_pdffonts=real.bin_pdffonts,
            bin_pdfimages=real.bin_pdfimages,
            bin_tesseract=real.bin_tesseract,
        )

    def _write_mixed_pdf(self, path):
        from PIL import Image, ImageDraw
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        scan = Image.new("RGB", (800, 400), "white")
        draw = ImageDraw.Draw(scan)
        draw.text((40, 100), "SCANNED PAGE TEXT 12345", fill="black")
        scan_path = path + ".png"
        scan.save(scan_path)
        self.addCleanup(lambda: os.path.exists(scan_path) and os.unlink(scan_path))

        doc = canvas.Canvas(path, pagesize=letter)
        doc.drawString(
            60, 700,
            "Native text page one with enough readable words to pass the gate.",
        )
        doc.showPage()
        for x in (50, 200, 300, 400):
            doc.line(x, 650, x, 750)
        for y in (650, 680, 715, 750):
            doc.line(50, y, 400, y)
        for x, y, text in (
            (60, 730, "Test"), (210, 730, "Result"), (310, 730, "Unit"),
            (60, 695, "ALT"), (210, 695, "35.5"), (310, 695, "U/L"),
            (60, 660, "AST"), (210, 660, "29.3"), (310, 660, "U/L"),
        ):
            doc.drawString(x, y, text)
        doc.showPage()
        doc.drawImage(scan_path, 50, 300, width=500, height=250)
        doc.showPage()
        doc.save()

    def test_text_table_scan_preserves_order_and_routes_scan_to_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mixed.pdf")
            self._write_mixed_pdf(path)
            probe = ocr.probe_pdf(path, self.caps())
            self.assertEqual(probe["routing"]["native_pages"], [1, 2])
            self.assertEqual(probe["routing"]["ocr_pages"], [3])

            def fake_tesseract(img_path, lang, psm, caps, verbose=False):
                # Only the scan page (page 3) should ever reach the engine.
                self.assertIn("3", os.path.basename(img_path))
                return ("SCANNED PAGE TEXT 12345", 95.0,
                        [{"text": "SCANNED", "conf": 95, "bbox": [0, 0, 10, 10]}])

            with mock.patch.object(ocr, "ocr_tesseract", side_effect=fake_tesseract):
                pages = ocr.recognize(
                    path,
                    ocr.RecognizeOptions(engine="tesseract", dpi=150),
                    caps=self.caps(),
                )

        self.assertEqual([page["n"] for page in pages], [1, 2, 3])
        self.assertEqual([page["source"] for page in pages],
                         ["text_layer", "text_layer", "tesseract"])
        self.assertIn("Native text page one", pages[0]["text"])
        self.assertIn("| Test | Result | Unit |", pages[1]["markdown"])
        self.assertIn("SCANNED PAGE TEXT 12345", pages[2]["text"])

    def _write_cover_logo_scan_pdf(self, path):
        """Page 1: short cover title. Page 2: readable text + small logo.
        Page 3: full-page scan. Cover and logo pages must stay native."""
        from PIL import Image, ImageDraw
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        scan = Image.new("RGB", (1700, 2200), "white")
        draw = ImageDraw.Draw(scan)
        draw.text((100, 200), "FULL PAGE SCANNED BODY TEXT", fill="black")
        scan_path = path + ".scan.png"
        scan.save(scan_path)
        self.addCleanup(
            lambda: os.path.exists(scan_path) and os.unlink(scan_path)
        )
        logo = Image.new("RGB", (120, 40), "white")
        ld = ImageDraw.Draw(logo)
        ld.rectangle([0, 0, 119, 39], outline="black")
        logo_path = path + ".logo.png"
        logo.save(logo_path)
        self.addCleanup(
            lambda: os.path.exists(logo_path) and os.unlink(logo_path)
        )

        doc = canvas.Canvas(path, pagesize=letter)
        # Page 1: short cover title only (well under 30 chars).
        doc.setFont("Helvetica-Bold", 24)
        doc.drawString(72, 600, "Annual Report")
        doc.showPage()
        # Page 2: readable text layer with a small incidental logo.
        doc.setFont("Helvetica", 12)
        doc.drawImage(logo_path, 50, 720, width=120, height=40)
        doc.drawString(60, 680,
                       "This page has a normal readable text layer with plenty "
                       "of words to pass any density gate.")
        doc.showPage()
        # Page 3: a full-page scan with no text layer.
        doc.drawImage(scan_path, 0, 0, width=612, height=792)
        doc.showPage()
        doc.save()

    def test_short_cover_and_incidental_logo_stay_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cover_logo_scan.pdf")
            self._write_cover_logo_scan_pdf(path)
            probe = ocr.probe_pdf(path, self.caps())
            # Only the full-page scan (page 3) needs OCR; the short cover (1)
            # and the logo-bearing text page (2) stay native.
            self.assertEqual(probe["routing"]["native_pages"], [1, 2])
            self.assertEqual(probe["routing"]["ocr_pages"], [3])
            cover = next(r for r in probe["page_routes"] if r["page"] == 1)
            logo = next(r for r in probe["page_routes"] if r["page"] == 2)
            self.assertEqual(cover["route"], "native")
            self.assertEqual(logo["route"], "native")

            ocr_calls = []

            def fake_tesseract(img_path, lang, psm, caps, verbose=False):
                ocr_calls.append(os.path.basename(img_path))
                self.assertIn("3", os.path.basename(img_path))
                return ("FULL PAGE SCANNED BODY TEXT", 95.0, [])

            with mock.patch.object(ocr, "ocr_tesseract", side_effect=fake_tesseract):
                pages = ocr.recognize(
                    path, ocr.RecognizeOptions(engine="tesseract", dpi=150),
                    caps=self.caps(),
                )
        self.assertEqual(ocr_calls, [c for c in ocr_calls if "3" in c])
        self.assertEqual([page["source"] for page in pages],
                         ["text_layer", "text_layer", "tesseract"])
        self.assertIn("Annual Report", pages[0]["text"])

    def test_native_pages_never_reach_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mixed.pdf")
            self._write_mixed_pdf(path)
            vision_calls = []

            def fake_vision(img_paths, **kwargs):
                vision_calls.append([page for page, _ in img_paths])
                return "VISION PAGE 3 TEXT"

            with mock.patch.object(ocr, "vision_ocr", side_effect=fake_vision):
                pages = ocr.recognize(
                    path,
                    ocr.RecognizeOptions(
                        engine="vision", vision_api_key="k",
                        vision_model="m", dpi=150,
                    ),
                    caps=self.caps(),
                )

        # Vision is asked only for the scan page, once, with its own number.
        self.assertEqual(vision_calls, [[3]])
        self.assertEqual([page["n"] for page in pages], [1, 2, 3])
        self.assertEqual(pages[0]["source"], "text_layer")
        self.assertEqual(pages[1]["source"], "text_layer")
        self.assertEqual(pages[2]["source"], "vision")
        self.assertIn("VISION PAGE 3 TEXT", pages[2]["text"])

    def test_skip_ocr_still_extracts_native_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mixed.pdf")
            self._write_mixed_pdf(path)

            def fail_tesseract(*args, **kwargs):
                raise AssertionError("native/skip path must not OCR")

            with mock.patch.object(ocr, "ocr_tesseract", side_effect=fail_tesseract):
                pages = ocr.recognize(
                    path,
                    ocr.RecognizeOptions(engine="tesseract", skip_ocr=True, dpi=150),
                    caps=self.caps(),
                )

        self.assertEqual([page["n"] for page in pages], [1, 2, 3])
        self.assertEqual(pages[0]["source"], "text_layer")
        self.assertEqual(pages[1]["source"], "text_layer")
        self.assertTrue(pages[2]["skipped"])
        self.assertIn("Native text page one", pages[0]["text"])


class NativeOnlyNeedsNoEngine(unittest.TestCase):
    def test_native_pdf_with_escalation_does_not_require_engine(self):
        probe = probe_with_routes([(1, "native"), (2, "native")])

        def fail_engine(*args, **kwargs):
            raise AssertionError("native-only PDF must not run an engine")

        with tempfile.NamedTemporaryFile(suffix=".pdf") as source:
            with (mock.patch.object(ocr, "probe_pdf", return_value=probe),
                  mock.patch.object(ocr, "auto_dpi", return_value=150),
                  mock.patch.object(ocr, "resolve_preprocess", return_value="none"),
                  mock.patch.object(ocr, "extract_text_layer",
                                    return_value=["one", "two"]),
                  mock.patch.object(ocr, "extract_text_pdf_tables",
                                    return_value={}),
                  mock.patch.object(ocr, "extract_text_layer_layout",
                                    return_value={}),
                  mock.patch.object(ocr, "ocr_tesseract", side_effect=fail_engine),
                  mock.patch.object(ocr, "ocr_easyocr", side_effect=fail_engine)):
                pages = ocr.recognize(
                    source.name,
                    ocr.RecognizeOptions(
                        engine="tesseract", auto_escalate=("easyocr",), dpi=150,
                    ),
                    caps=fake_caps(),
                )
        self.assertEqual([page["source"] for page in pages],
                         ["text_layer", "text_layer"])


class PagewiseEscalation(unittest.TestCase):
    def _run(self, escalate, *, native_fail=False):
        probe = probe_with_routes([(1, "native"), (2, "ocr")])
        calls = []

        def recognize_once(path, attempt, caps, cache, tmpdir):
            calls.append((attempt.engine, attempt.pages))
            pages = []
            if attempt.engine == "tesseract" and attempt.pages in ("", "2"):
                if attempt.pages == "":
                    pages.append({"n": 1, "source": "text_layer",
                                  "mean_conf": 100.0, "flag": None,
                                  "text": "native", "issues": [], "words": []})
                pages.append({"n": 2, "source": "tesseract", "mean_conf": 40.0,
                              "flag": "review-vision", "text": "weak",
                              "issues": ["low_confidence"], "words": []})
            if attempt.engine == "easyocr":
                pages.append({"n": 2, "source": "easyocr", "mean_conf": 90.0,
                              "flag": None, "text": "scan",
                              "words": [{"text": "scan"}]})
            return pages

        options = ocr.RecognizeOptions(
            engine="tesseract", auto_escalate=escalate, dpi=150,
        )
        with tempfile.NamedTemporaryFile(suffix=".pdf") as source:
            with (mock.patch.object(ocr, "probe_pdf", return_value=probe),
                  mock.patch.object(ocr, "_process_file_once",
                                    side_effect=recognize_once)):
                pages = ocr.process_file(
                    source.name, options, fake_caps(), ocr.Cache(None),
                    tempfile.gettempdir(),
                )
        return pages, calls

    def test_only_ocr_pages_are_escalated(self):
        pages, calls = self._run(("easyocr",))
        self.assertEqual([page["n"] for page in pages], [1, 2])
        self.assertEqual(pages[0]["source"], "text_layer")
        self.assertEqual(pages[1]["source"], "easyocr")
        self.assertEqual(pages[1]["decision"]["baseline"], "tesseract")
        self.assertEqual(
            [item["engine"] for item in pages[1]["decision"]["attempts"]],
            ["tesseract", "easyocr"],
        )


class JsonRoutingMetadata(unittest.TestCase):
    def test_json_report_lists_native_and_ocr_pages(self):
        pages = [
            {"n": 1, "source": "text_layer", "mean_conf": 100.0,
             "flag": None, "text": "native", "issues": [], "words": []},
            {"n": 2, "source": "tesseract", "mean_conf": 90.0,
             "flag": None, "text": "scan", "issues": [], "words": []},
        ]
        document = json.loads(ocr.to_json(pages, {
            "file": "mixed.pdf", "engine": "tesseract", "lang": "eng",
            "dpi": 150, "preprocess": "auto", "min_conf": 60.0,
        }))
        self.assertEqual(document["schema_version"], ocr.OCR_OUTPUT_SCHEMA_VERSION)
        routing = document["report"]["routing"]
        self.assertEqual(routing["native_pages"], [1])
        self.assertEqual(routing["ocr_pages"], [2])
        self.assertEqual(routing["counts"], {"native": 1, "ocr": 1, "pages": 2})


class ProbeCliMetadata(unittest.TestCase):
    def test_probe_emits_routing_fields(self):
        result = probe_with_routes([(1, "native"), (2, "ocr")])
        with tempfile.NamedTemporaryFile(suffix=".pdf") as source:
            capture = __import__("io").StringIO()
            with (mock.patch.object(ocr_cli, "Caps", return_value=types.SimpleNamespace()),
                  mock.patch.object(ocr_cli, "probe_input", return_value=result),
                  mock.patch.object(sys, "stdout", capture)):
                ocr_cli.run([source.name, "--probe"])
        document = json.loads(capture.getvalue())
        self.assertEqual(document["routing"]["native_pages"], [1])
        self.assertEqual(document["routing"]["ocr_pages"], [2])
        self.assertEqual(document["page_routes"][1]["route"], "ocr")


class MergePagewise(unittest.TestCase):
    def test_merge_preserves_numeric_order(self):
        native = [{"n": 1}, {"n": 3}]
        ocr_pages = [{"n": 2}, {"n": 4}]
        merged = ocr._merge_pagewise(native, ocr_pages)
        self.assertEqual([page["n"] for page in merged], [1, 2, 3, 4])

    def test_rejected_marker_is_per_page(self):
        probe = probe_with_routes([(1, "native"), (2, "ocr")])
        probe["page_routes"][1]["text_layer_rejected"] = True
        pages = [
            {"n": 1, "source": "text_layer", "issues": []},
            {"n": 2, "source": "tesseract", "issues": []},
        ]
        ocr._cache_and_return(ocr.Cache(None), "k", pages, probe)
        self.assertEqual(pages[0]["issues"], [])
        self.assertIn("text_layer_rejected", pages[1]["issues"])


if __name__ == "__main__":
    unittest.main()