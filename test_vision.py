import base64
import importlib.util
import json
import plistlib
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf
from PIL import Image, ImageDraw, ImageStat

import ocr_engine
from schematic_imaging import (
    classify_scan,
    despeckle_bitonal,
    detect_content_bbox,
    encode_image_for_vision,
    estimate_skew,
    map_bbox_from_rotated,
    map_bbox_to_rotated,
    normalize_illumination,
    preprocess_image,
    rotate_image_cw,
)
import convert


spec = importlib.util.spec_from_file_location(
    "manual_server", Path(__file__).parent / "mcp-server" / "main.py",
)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class TileTests(unittest.TestCase):
    def test_overlap_and_remainder_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            image = Image.new("L", (101, 103), 255)
            image.paste(0, (100, 102, 101, 103))
            image.save(path)
            tiles = server._crop_image_tiles(path, (2, 2), enhance=False)
            decoded = [Image.open(BytesIO(base64.b64decode(data))) for data, _ in tiles]
            self.assertEqual([tile.size for tile in decoded], [(53, 54), (54, 54), (53, 55), (54, 55)])
            self.assertLess(decoded[-1].getpixel((53, 54)), 60)

    def test_invalid_grid_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (10, 10)).save(path)
            for grid, overlap in [((0, 2), 0.1), ((11, 2), 0.1), ((2, 2), -0.1), ((2, 2), 1)]:
                with self.subTest(grid=grid, overlap=overlap), self.assertRaises(ValueError):
                    server._crop_image_tiles(path, grid, overlap)


class ManualFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manual = self.root / "manual"
        self.manual.mkdir()
        self.schematic = self.manual / "board-schematic-p001.png"
        self.parts = self.manual / "board-parts-p002.png"
        for image in (self.schematic, self.parts):
            Image.new("L", (300, 300), 255).save(image)
        (self.manual / "01-schematic.md").write_text("# AWH-046\n![board]({})".format(self.schematic.name))
        (self.manual / "02-parts-list.md").write_text("# AWH-046\n![parts]({})".format(self.parts.name))
        self.patches = [patch.object(server, "MANUALS_DIR", self.root),
                        patch.object(server, "VISION_MODEL", "test-base-model"),
                        patch.object(server, "HARD_VISION_MODEL", "test-hard-model"),
                        patch.object(server, "ANALYSIS_MODEL", "test-analysis-model"),
                        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key", "SCHEMATIC_MAX_HARD_CALLS": "2"}),
                        patch("sys.stderr", new=StringIO())]
        for context in self.patches:
            context.start()
            self.addCleanup(context.stop)

class CrossCheckTests(ManualFixture):
    def test_stalled_pass_escalates_and_persists_reusable_readings(self):
        existing = {"components": [{"designator": "R101", "value": "4.7k"}], "nets": [{"id": "GND"}]}
        server._save_circuit_json(self.manual, "AWH-046", existing)

        def vision(client, images, prompt, max_tokens=4096, model=None):
            if prompt.startswith("Extract component"):
                return "R101\nR102"
            return "R101\nR102" if model == server.HARD_VISION_MODEL else "R10?"

        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertIn("100%", report)
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 1)
        self.assertEqual(len(hard_calls[0].args[1]), 2)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(saved["components"], existing["components"])
        self.assertEqual(saved["nets"], existing["nets"])
        self.assertEqual(saved["schematicReadings"]["designators"]["R101"]["status"], "confirmed")
        with patch.object(server, "_vision_call") as call, patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
            cached_report = server.cross_check_schematic("manual", "AWH-046")
        call.assert_not_called()
        self.assertIn("Reused 2 cached confirmed labels", cached_report)
        with patch.object(server, "_vision_call", return_value="R101\nR102") as call:
            server.cross_check_schematic("manual", "AWH-046", refresh=True)
        self.assertGreater(call.call_count, 0)

    def test_native_labels_skip_schematic_vision(self):
        metadata = {"version": 1, "image_sha256": server._source_fingerprints([self.schematic])[self.schematic.name],
                    "words": [{"text": "R101", "visible": True, "bbox": [0.1, 0.1, 0.2, 0.2]}]}
        self.schematic.with_suffix(".text.json").write_text(json.dumps(metadata))
        with patch.object(server, "_vision_call", return_value="R101") as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertEqual(call.call_count, 1)
        self.assertIn("100%", report)

    def test_uncertainty_never_counts_as_confirmed_and_budget_is_enforced(self):
        def vision(client, images, prompt, max_tokens=4096, model=None):
            return "R101" if prompt.startswith("Extract component") else "R101?"
        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 2)
        self.assertIn("Final coverage: **0%**", report)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(saved["schematicReadings"]["designators"]["R101"]["status"], "uncertain")


    def test_partial_parts_list_is_not_reused(self):
        with patch.object(server, "_vision_call", side_effect=["R101\nR10?", "R101"]):
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertIn("coverage is provisional", report)
        with patch.object(server, "_vision_call", return_value="R101") as call:
            server.cross_check_schematic("manual", "AWH-046")
        self.assertEqual(call.call_count, 2)


class NetlistTests(ManualFixture):
    def test_netlist_reuses_labels_escalates_uncertain_connections_and_preserves_cache(self):
        with patch.object(server, "_vision_call", return_value="R101\nR102"):
            server.cross_check_schematic("manual", "AWH-046")

        def vision(client, images, prompt, max_tokens=4096, model=None):
            if model == server.HARD_VISION_MODEL:
                return "R102 p1_n1 GND 100"
            if prompt.startswith("You are an expert"):
                self.assertIn("Prior label readings", prompt)
                return "R101 VCC n1 4700\nR102 n1? GND 100"
            return "R102 n9 GND 100"

        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.generate_netlist("manual", "AWH-046")
        self.assertIn("Final coverage: **100%**", report)
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 1)
        self.assertEqual(len(hard_calls[0].args[1]), 3)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(len(saved["components"]), 2)
        self.assertIn("schematicReadings", saved)
        shared = next(net for net in saved["nets"] if net["id"] == "p1_n1")
        self.assertEqual(len(shared["connectedPins"]), 2)
        self.assertTrue(all(pin["netID"] for component in saved["components"] for pin in component["pins"]))

    def test_uncertain_connections_do_not_count_or_save(self):
        entries, netted = server._parse_spice_lines("R101 n1? GND 100\nR102 n2 GND 200?")
        self.assertFalse(netted)
        self.assertFalse(server._resolved_designators(entries))
        with patch.object(server, "_vision_call", return_value="R101 n1? GND 100"):
            report = server.generate_netlist("manual", "AWH-046")
        self.assertIn("* UNRESOLVED:", report)
        self.assertIsNone(server._load_circuit_json(self.manual, "AWH-046"))

    def test_pin_names_override_component_array_order(self):
        circuit = {"components": [{"designator": "Q101", "pins": [{"id": "B"}, {"id": "C"}, {"id": "E"}]}]}
        entries, _ = server._parse_spice_lines("Q101 VCC IN GND NPN")
        updated = server._spice_to_circuit_json(entries, circuit)
        self.assertEqual({pin["id"]: pin["netID"] for pin in updated["components"][0]["pins"]},
                         {"C": "VCC", "B": "IN", "E": "GND"})
        self.assertNotIn("netID", circuit["components"][0]["pins"][0])

    def test_save_false_leaves_existing_json_unchanged(self):
        path = server._save_circuit_json(self.manual, "AWH-046", {"components": [], "nets": [], "custom": "keep"})
        before = path.read_bytes()
        with patch.object(server, "_vision_call", return_value="R101 VCC GND 100"):
            report = server.generate_netlist("manual", "AWH-046", save_json=False)
        self.assertIn("R101 VCC GND 100", report)
        self.assertEqual(path.read_bytes(), before)


class RetryAndCacheTests(unittest.TestCase):
    def test_hard_budget_can_be_disabled_or_bounded(self):
        for value, expected in [("0", 0), ("-1", 0), ("50", 20), ("invalid", 4)]:
            with self.subTest(value=value), patch.dict("os.environ", {"SCHEMATIC_MAX_HARD_CALLS": value}):
                self.assertEqual(server._hard_call_budget(), expected)

    def test_model_override_and_truncated_responses(self):
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="R101")],
        )
        self.assertEqual(server._vision_call(client, [], "read", model="hard-model"), "R101")
        self.assertEqual(client.messages.create.call_args.kwargs["model"], "hard-model")
        client.messages.create.return_value.stop_reason = "max_tokens"
        with self.assertRaises(ValueError):
            server._vision_call(client, [], "read")

    def test_cache_invalidates_changed_sources_and_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (100, 100), 255).save(path)
            cache = {
                "version": 1, "schematicImages": [path.name], "settings": server._reading_settings(),
                "sources": server._source_fingerprints([path]), "designators": {"R101": {"status": "confirmed"}},
            }
            circuit = {"components": [], "schematicReadings": cache}
            self.assertEqual(server._cached_readings(circuit, [path]), cache)
            with patch.object(server, "VISION_MODEL", "different"):
                self.assertEqual(server._cached_readings(circuit, [path]), {})
            Image.new("L", (100, 100), 0).save(path)
            self.assertEqual(server._cached_readings(circuit, [path]), {})

    def test_crops_target_cached_locations_and_keep_raw_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (300, 300), 255).save(path)
            readings = {"R101": {"evidence": [{"image": path.name, "bbox": [0.1, 0.1, 0.2, 0.2]}]}}
            tiles = list(server._refinement_tiles(path, (3, 3), {"R101"}, readings, hard=True))
            self.assertEqual(len(tiles), 1)
            self.assertEqual(tiles[0][0], 0)
            self.assertEqual(len(tiles[0][1]), 2)


class TextEvidenceTests(unittest.TestCase):
    def test_convert_mixed_manual_to_default_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "Mixed Manual.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=300, height=200)
                page.insert_text((20, 40), "R101 4.7k C102 100u")
                page.insert_text((20, 60), "Power Amplifier Assembly (AWH-046)")
                page = document.new_page(width=300, height=200)
                image = Image.new("L", (300, 200), 210)
                drawing = ImageDraw.Draw(image)
                drawing.line((20, 100, 280, 100), fill=160, width=2)
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                page.insert_image(page.rect, stream=buffer.getvalue())
                document.set_toc([[1, "Power Amplifier Assembly (AWH-046)", 1],
                                  [1, "Parts List (AWH-046)", 2]])
                document.save(pdf)
            with patch.object(convert, "DEFAULT_OUTPUT_DIR", root / "Schematics"), redirect_stdout(StringIO()):
                convert.convert_pdf(str(pdf))
            output = root / "Schematics" / "mixed-manual"
            self.assertTrue((output / "_index.md").exists())
            self.assertEqual(len(list(output.glob("*.png"))), 2)
            metadata = [json.loads(path.read_text()) for path in sorted(output.glob("*.text.json"))]
            self.assertEqual(len(metadata), 2)
            self.assertEqual(sorted(bool(item["words"]) for item in metadata), [False, True])

    def test_text_schematic_keeps_image_and_positioned_labels(self):
        with tempfile.TemporaryDirectory() as directory, pymupdf.open() as document:
            page = document.new_page(width=300, height=200)
            page.insert_text((20, 40), "R101 4.7k C102 100u POWER AMPLIFIER AWH-046")
            page.insert_text((20, 80), "R999", render_mode=3)
            section = {
                "title": "Power Amplifier Assembly (AWH-046)", "pages": {0},
                "text_parts": [(0, page.get_text())],
            }
            output = Path(directory)
            result = convert.write_section(section, 1, output, ["text"], document, "schematic")
            self.assertEqual(len(result[-1]), 1)
            image_path = output / result[-1][0]
            evidence = server._native_designators(image_path)
            self.assertIn("R101", evidence)
            self.assertIn("C102", evidence)
            self.assertNotIn("R999", evidence)
            self.assertTrue(all(0 <= coord <= 1 for coord in evidence["R101"][0]["bbox"]))
            self.assertIn("R999", server._page_text_context(image_path))
            image_path.write_bytes(b"changed image")
            self.assertEqual(server._native_designators(image_path), {})

    def test_legacy_images_work_without_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(server._native_designators(Path(directory) / "legacy.png"), {})


class StorageTests(unittest.TestCase):
    def test_entry_points_share_storage_root(self):
        expected = Path("/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics")
        self.assertEqual(server.MANUALS_DIR, expected)
        self.assertEqual(server.SCHEMATICS_DIR, expected)
        self.assertEqual(convert.DEFAULT_OUTPUT_DIR, expected)
        workflow_path = Path(__file__).parent / "Extract for Claude.workflow/Contents/document.wflow"
        with workflow_path.open("rb") as stream:
            workflow = plistlib.load(stream)
        command = workflow["actions"][0]["action"]["ActionParameters"]["COMMAND_STRING"]
        self.assertIn('OUTPUT_DIR="{}"'.format(expected), command)
        self.assertNotIn("Claude-Manuals", command)


class PreprocessingTests(unittest.TestCase):
    def test_deskew_low_contrast_scan_without_mutating_original(self):
        image = Image.new("L", (600, 400), 210)
        drawing = ImageDraw.Draw(image)
        for position in range(40, 380, 30):
            drawing.line((50, position, 550, position), fill=160, width=2)
        tilted = image.rotate(2, expand=True, fillcolor=210)
        before = tilted.tobytes()
        self.assertAlmostEqual(estimate_skew(tilted), -2, delta=0.3)
        enhanced = preprocess_image(tilted)
        self.assertLess(abs(estimate_skew(enhanced)), 0.3)
        self.assertGreater(ImageStat.Stat(enhanced).stddev[0], ImageStat.Stat(tilted).stddev[0])
        self.assertEqual(tilted.tobytes(), before)

    def test_blank_and_disabled_preprocessing(self):
        image = Image.new("L", (80, 60), 210)
        self.assertEqual(estimate_skew(image), 0)
        self.assertEqual(preprocess_image(image).size, image.size)
        with patch.dict("os.environ", {"SCHEMATIC_PREPROCESS": "0"}):
            self.assertEqual(preprocess_image(image).tobytes(), image.tobytes())

    def test_scan_classification_despeckle_illumination_and_vertical_skew(self):
        import numpy as np

        # 1. Bitonal scan with isolated 1-2px noise specks + 5x5 solder junction dot
        arr = np.full((240, 240), 255, dtype=np.uint8)
        arr[120:126, 120:126] = 0  # 6x6 junction dot (must be preserved)
        for y in range(10, 200, 12):
            for x in range(10, 200, 18):
                arr[y, x] = 0  # isolated 1px speckle
        self.assertEqual(classify_scan(Image.fromarray(arr)), "bitonal")
        cleaned = despeckle_bitonal(arr)
        self.assertEqual(int(cleaned[10, 10]), 255)
        self.assertEqual(int(cleaned[122, 122]), 0)

        # 2. Uneven spine-shadowed grayscale scan normalized to uniform background
        grad = np.tile(np.linspace(140, 235, 240, dtype=np.uint8), (240, 1))
        grad[100:103, 40:200] = 30
        norm = normalize_illumination(grad)
        self.assertGreater(float(np.mean(norm[:, 10:30])), 230.0)
        self.assertLess(int(norm[101, 100]), 120)

        # 3. Vertical-only schematic lines still detect skew angle accurately
        vert_img = Image.new("L", (400, 600), 220)
        draw = ImageDraw.Draw(vert_img)
        for x in range(40, 360, 30):
            draw.line((x, 40, x, 560), fill=40, width=2)
        tilted = vert_img.rotate(2.5, expand=True, fillcolor=220)
        self.assertAlmostEqual(estimate_skew(tilted), -2.5, delta=0.4)

    def test_rotation_bbox_round_trip_and_png_vision_encoding(self):
        # Place a unique dark marker block on a non-square image and verify coordinate mapping for 0/90/180/270
        w, h = 200, 120
        orig_box = [0.15, 0.25, 0.35, 0.45]
        for deg in (0, 90, 180, 270):
            rot_box = map_bbox_to_rotated(orig_box, deg)
            back = map_bbox_from_rotated(rot_box, deg)
            for a, b in zip(orig_box, back):
                self.assertAlmostEqual(a, b, places=5)
            img = Image.new("L", (w, h), 255)
            ImageDraw.Draw(img).rectangle(
                (int(orig_box[0] * w), int(orig_box[1] * h), int(orig_box[2] * w) - 1, int(orig_box[3] * h) - 1),
                fill=0,
            )
            rotated = rotate_image_cw(img, deg)
            rw, rh = rotated.size
            cx = int(((rot_box[0] + rot_box[2]) / 2) * rw)
            cy = int(((rot_box[1] + rot_box[3]) / 2) * rh)
            self.assertEqual(rotated.getpixel((cx, cy)), 0)

        b64, mime, ew, eh = encode_image_for_vision(Image.new("L", (300, 200), 255), prefer_png=True)
        self.assertEqual(mime, "image/png")
        self.assertEqual((ew, eh), (300, 200))
        self.assertTrue(len(b64) > 0)


class ExtractionAndOcrTests(unittest.TestCase):
    def test_hidden_ocr_pages_classified_as_image_and_oversized_pages_capped(self):
        with pymupdf.open() as doc:
            # Page 1: hidden OCR layer (render_mode=3) like Technics SL-1200MK2
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((30, 50), "REPLACEMENT PARTS LIST " * 10, render_mode=3)
            # Page 2: malformed giant 5100x6324 pt page like Proton D940
            p2 = doc.new_page(width=5100, height=6324)
            self.assertEqual(convert.classify_pages(doc, set()), ["image", "image"])
            self.assertEqual(convert.sections_from_fonts(doc, set(), ["image", "image"]), [])
            mat = convert._choose_render_matrix(p2, convert.DPI_SCHEMATIC, convert.MAX_SCHEMATIC_PX)
            self.assertLessEqual(max(p2.rect.width * mat.a, p2.rect.height * mat.d), convert.MAX_SCHEMATIC_PX + 1)

    def test_assembly_codes_exclude_model_number_and_support_multiple_brands(self):
        model_tokens = convert._normalize_model_tokens("SL5_SM_TECHNICS")
        self.assertIsNone(convert.extract_assembly_code("DISASSEMBLY INSTRUCTIONS (SL-5)", model_tokens))
        self.assertEqual(convert.extract_assembly_code("Power Amplifier Assembly (AWH-046)"), "AWH-046")
        self.assertEqual(convert.extract_assembly_code("Main Board PCB 19-1361"), "PCB 19-1361")
        self.assertEqual(convert.extract_assembly_code("Power Supply Board (P800)"), "P800")
        self.assertEqual(convert.extract_assembly_code("Driver Board (F-2624)"), "F-2624")

    def test_ocr_two_column_parts_table_and_designator_expansion(self):
        lines = [
            {"text": "Parts List (AWH-046)", "bbox": [0.10, 0.05, 0.80, 0.08], "confidence": 1.0},
            {"text": "Symbol", "bbox": [0.10, 0.12, 0.16, 0.14], "confidence": 1.0},
            {"text": "Description", "bbox": [0.20, 0.12, 0.30, 0.14], "confidence": 1.0},
            {"text": "Part No.", "bbox": [0.38, 0.12, 0.45, 0.14], "confidence": 1.0},
            {"text": "R1", "bbox": [0.10, 0.16, 0.13, 0.18], "confidence": 1.0},
            {"text": "560", "bbox": [0.20, 0.16, 0.25, 0.18], "confidence": 1.0},
            {"text": "RS1P", "bbox": [0.38, 0.16, 0.44, 0.18], "confidence": 1.0},
            {"text": "R2", "bbox": [0.10, 0.20, 0.13, 0.22], "confidence": 1.0},
            {"text": "2.2k", "bbox": [0.20, 0.20, 0.25, 0.22], "confidence": 1.0},
            {"text": "RD1/4", "bbox": [0.38, 0.20, 0.44, 0.22], "confidence": 1.0},
            {"text": "C1", "bbox": [0.56, 0.16, 0.59, 0.18], "confidence": 1.0},
            {"text": "100u", "bbox": [0.66, 0.16, 0.72, 0.18], "confidence": 1.0},
            {"text": "CEA101", "bbox": [0.82, 0.16, 0.90, 0.18], "confidence": 1.0},
            {"text": "C2", "bbox": [0.56, 0.20, 0.59, 0.22], "confidence": 1.0},
            {"text": "47u", "bbox": [0.66, 0.20, 0.72, 0.22], "confidence": 1.0},
            {"text": "CEA470", "bbox": [0.82, 0.20, 0.90, 0.22], "confidence": 1.0},
            {"text": "C3", "bbox": [0.56, 0.24, 0.59, 0.26], "confidence": 1.0},
            {"text": "10u", "bbox": [0.66, 0.24, 0.72, 0.26], "confidence": 1.0},
            {"text": "CEA100", "bbox": [0.82, 0.24, 0.90, 0.26], "confidence": 1.0},
            {"text": "R3", "bbox": [0.10, 0.24, 0.13, 0.26], "confidence": 1.0},
            {"text": "10k", "bbox": [0.20, 0.24, 0.25, 0.26], "confidence": 1.0},
            {"text": "RD103", "bbox": [0.38, 0.24, 0.44, 0.26], "confidence": 1.0},
        ]
        md = ocr_engine.ocr_lines_to_markdown(lines, is_parts_list=True)
        # Left column rows (R1..R3) appear before right column rows (C1..C3)
        self.assertLess(md.index("| R3 |"), md.index("| C1 |"))
        self.assertEqual(
            ocr_engine.extract_designators_from_text("D203~D206 IC201 VR301 R4560K"),
            ["D203", "D204", "D205", "D206", "IC201", "VR301"],
        )
        self.assertEqual(
            ocr_engine.extract_semiconductors("AN6680 2SA798-F STV4H TC001 TC9157AP"),
            ["2SA798-F", "AN6680", "STV4H", "TC9157AP"],
        )


class NewMcpToolsAndValidationTests(ManualFixture):
    def test_search_manual_locate_component_get_parts_list_and_region_crop(self):
        # Populate sidecar with local OCR word and parts table in markdown
        sha = server._source_fingerprints([self.schematic])[self.schematic.name]
        meta = {
            "version": 1, "page": 1, "image_sha256": sha, "orientation": 90,
            "words": [{"text": "Q5", "visible": False, "source": "local-ocr", "confidence": 0.95, "bbox": [0.4, 0.4, 0.5, 0.5]}],
        }
        self.schematic.with_suffix(".text.json").write_text(json.dumps(meta))
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List (AWH-046)\n`parts-list` | **Board:** `AWH-046`\n"
            "![parts]({})\n\n| Designator | Description | Part No. |\n| --- | --- | --- |\n| Q5 | Transistor | 2SD357-C |\n".format(self.parts.name)
        )

        search_out = server.search_manual("manual", "2SD357")
        self.assertIn("2SD357-C", search_out)

        parts_out = server.get_parts_list("manual", "AWH-046")
        self.assertIn("| Q5 |", parts_out)

        loc = server.locate_component("manual", "Q5", "AWH-046")
        self.assertEqual(len(loc), 2)
        self.assertIn("Located `Q5`", loc[0].text)
        self.assertEqual(loc[1].type, "image")

        # get_schematic supports board_id='ALL' and named zoom regions
        zoomed = server.get_schematic("manual", "ALL", page=1, region="top-left", enhance=True)
        self.assertTrue(any(getattr(item, "type", None) == "image" for item in zoomed))

    def test_multiterminal_spice_sanity_checks_and_prompt_caching(self):
        entries, netted = server._parse_spice_lines(
            "X_IC201 VCC GND IN1 OUT1 AN6680\n"
            "VR301 VCC WIPER GND 10k\n"
            "R101 VCC VCC 100\n"
            "Q101 GND GND GND NPN\n"
        )
        self.assertIn("IC201", netted)
        self.assertIn("VR301", netted)
        validated, warnings = server._validate_spice_entries(entries)
        resolved = server._resolved_designators(validated)
        self.assertIn("IC201", resolved)
        self.assertIn("VR301", resolved)
        self.assertNotIn("R101", resolved)
        self.assertNotIn("Q101", resolved)
        self.assertTrue(any("R101" in w for w in warnings))
        self.assertTrue(any("Q101" in w for w in warnings))

        # Verify ephemeral cache_control is attached when 3-tuple image has cache=True
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="OK")],
        )
        server._vision_call(client, [("AAAA", "image/png", True), ("BBBB", "image/png")], "test")
        sent_content = client.messages.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(sent_content[0].get("cache_control"), {"type": "ephemeral"})
        self.assertNotIn("cache_control", sent_content[1])

    def test_board_matching_uses_word_boundaries(self):
        self.assertTrue(server._board_matches_section("P800", Path("01.md"), "# Power Supply (P800)"))
        self.assertFalse(server._board_matches_section("P8", Path("01.md"), "# Power Supply (P800)"))

    def test_analyze_schematic_uses_analysis_model_parts_list_quadrants_and_spread(self):
        # Add a second schematic page (simulating a 2-page foldout spread) + parts list table
        page2 = self.manual / "board-schematic-p002.png"
        Image.new("L", (300, 300), 255).save(page2)
        (self.manual / "01-schematic.md").write_text(
            "# AWH-046\n![p1]({})\n![p2]({})".format(self.schematic.name, page2.name)
        )
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List (AWH-046)\n`parts-list` | **Board:** `AWH-046`\n"
            "![parts]({})\n\n| Designator | Description | Part No. |\n| --- | --- | --- |\n"
            "| D401 | Pitch Lock LED | SVDGL9PR2 |\n| VR302 | 50kB Pitch | EVM503 |\n".format(self.parts.name)
        )

        # Single-page analysis: defaults to ANALYSIS_MODEL, sends overview + 4 quadrant crops, grounds in parts list, warns about 2-page spread
        with patch.object(server, "_vision_call", return_value="Analysis body") as call:
            out = server.analyze_schematic("manual", "AWH-046", page=1)
        self.assertEqual(call.call_args.kwargs["model"], server.ANALYSIS_MODEL)
        self.assertEqual(len(call.call_args.args[1]), 5)  # 1 overview + 4 quadrants
        self.assertIn("PARTS LIST REFERENCE", call.call_args.args[2])
        self.assertIn("Pitch Lock LED", call.call_args.args[2])
        self.assertIn("Parts-list grounded: yes", out)
        self.assertIn("end_page=2", out)

        # Spread analysis with explicit Opus override: analyzes pages 1-2 together (overview + left/right halves each = 6 views)
        with patch.object(server, "_vision_call", return_value="Spread body") as call:
            spread = server.analyze_schematic("manual", "AWH-046", page=1, end_page=2, model="claude-opus-5-5")
        self.assertEqual(call.call_args.kwargs["model"], "claude-opus-5-5")
        self.assertEqual(len(call.call_args.args[1]), 6)
        self.assertIn("Model: claude-opus-5-5", spread)
        self.assertIn("page 1-2", spread)

    def test_default_model_tiers_are_consistent_and_valid(self):
        import typing
        from anthropic.types.model_param import ModelParam

        clean_env = {k: v for k, v in dict(__import__("os").environ).items() if not k.startswith("SCHEMATIC_")}
        with patch.dict("os.environ", clean_env, clear=True):
            reloaded_spec = importlib.util.spec_from_file_location(
                "manual_server_defaults", Path(__file__).parent / "mcp-server" / "main.py",
            )
            reloaded = importlib.util.module_from_spec(reloaded_spec)
            reloaded_spec.loader.exec_module(reloaded)

        self.assertEqual(reloaded.VISION_MODEL, "claude-haiku-5-5")
        self.assertEqual(reloaded.VISION_MODEL, convert.VISION_MODEL)
        self.assertEqual(reloaded.HARD_VISION_MODEL, "claude-sonnet-5-5")
        self.assertEqual(reloaded.ANALYSIS_MODEL, reloaded.HARD_VISION_MODEL)
        self.assertNotEqual(reloaded.ANALYSIS_MODEL, reloaded.VISION_MODEL)

        # Verify defaults are real Anthropic SDK ModelParam literals
        valid_models = set()
        for arg in typing.get_args(ModelParam):
            valid_models.update(typing.get_args(arg))
        for model_id in (reloaded.VISION_MODEL, reloaded.HARD_VISION_MODEL, reloaded.ANALYSIS_MODEL, "claude-opus-5-5"):
            self.assertIn(model_id, valid_models)


class ReextractionHygieneTests(unittest.TestCase):
    def test_prune_moves_only_unproduced_generated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ("_index.md", "_manifest.json", "01-new.md", "new-schematic-p001.png",
                         "new-schematic-p001.text.json", "06-old-fragment.md", "old-p009.png",
                         "old-p009.text.json", "my-notes.txt"):
                (out / name).write_text("x")
            (out / "_circuits").mkdir()
            (out / "_circuits" / "ALL.json").write_text("{}")
            produced = {"_index.md", "_manifest.json", "01-new.md", "new-schematic-p001.png",
                        "new-schematic-p001.text.json"}
            moved = convert.prune_stale_outputs(out, produced)
            self.assertEqual(moved, ["06-old-fragment.md", "old-p009.png", "old-p009.text.json"])
            self.assertTrue((out / "_superseded" / "06-old-fragment.md").exists())
            self.assertFalse((out / "06-old-fragment.md").exists())
            self.assertTrue((out / "my-notes.txt").exists())
            self.assertTrue((out / "_circuits" / "ALL.json").exists())
            # A later run replaces the previous _superseded contents rather than piling up
            (out / "07-another-old.md").write_text("x")
            self.assertEqual(convert.prune_stale_outputs(out, produced | {"my-notes.txt"}), ["07-another-old.md"])
            self.assertEqual(sorted(f.name for f in (out / "_superseded").iterdir()), ["07-another-old.md"])
            self.assertEqual(convert.prune_stale_outputs(out, produced), [])

    def test_reextracting_a_pdf_clears_old_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "Small Manual.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=300, height=200)
                page.insert_text((20, 40), "Power Amplifier Assembly (AWH-046) R101 4.7k")
                document.set_toc([[1, "Power Amplifier Assembly (AWH-046)", 1]])
                document.save(pdf)
            with patch.object(convert, "DEFAULT_OUTPUT_DIR", root / "Schematics"), redirect_stdout(StringIO()):
                convert.convert_pdf(str(pdf))
                output = root / "Schematics" / "small-manual"
                (output / "54-old-adjustment.md").write_text("stale")
                (output / "old-adjustment-p013.png").write_bytes(b"stale")
                convert.convert_pdf(str(pdf))
            self.assertFalse((output / "54-old-adjustment.md").exists())
            self.assertTrue((output / "_superseded" / "old-adjustment-p013.png").exists())
            self.assertTrue((output / "_index.md").exists())
            self.assertTrue(any(output.glob("01-*.md")))


class ListManualsTests(unittest.TestCase):
    def test_groups_current_stale_pending_and_extracted_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / "technics-sl1200mk2-tt-sm"
            current.mkdir()
            (current / "_index.md").write_text("# idx")
            (current / "_manifest.json").write_text(json.dumps({"stats": {"total": 20, "ocr_backend": "vision"}}))
            (current / "p-p001.text.json").write_text("{}")
            old = root / "pioneer-sx-750"
            old.mkdir()
            (old / "_index.md").write_text("# idx")
            done_dl = root / "Technics SL-1200MK2"
            done_dl.mkdir()
            (done_dl / "Technics-SL1200MK2-tt-sm.pdf").write_bytes(b"%PDF")
            todo_dl = root / "Yamaha CR-2020"
            todo_dl.mkdir()
            (todo_dl / "Yamaha CR-2020 Service Manual.pdf").write_bytes(b"%PDF")
            (root / "_debug").mkdir()
            with patch.object(server, "MANUALS_DIR", root):
                listing = server.list_manuals()
            self.assertIn("Extracted manuals (1)", listing)
            self.assertIn("technics-sl1200mk2-tt-sm (20 pages", listing)
            self.assertIn("pioneer-sx-750", listing.split("Older extractions")[1])
            self.assertIn("re-extract recommended: no _manifest.json", listing)
            self.assertIn("Yamaha CR-2020/", listing.split("not yet extracted")[1])
            self.assertIn("already extracted (1): Technics SL-1200MK2", listing)
            self.assertNotIn("_debug", listing)


class TestPointAndPinoutTests(ManualFixture):
    def _sidecar(self, image, words):
        sha = server._source_fingerprints([image])[image.name]
        meta = {"version": 1, "page": 1, "image_sha256": sha, "orientation": 0, "words": [
            {"text": text, "visible": True, "source": "local-ocr", "confidence": 0.9, "bbox": bbox}
            for text, bbox in words]}
        image.with_suffix(".text.json").write_text(json.dumps(meta))

    def test_locate_component_reports_test_point_values_from_manual_text(self):
        self._sidecar(self.schematic, [("TP28", [0.5, 0.5, 0.55, 0.53])])
        (self.manual / "08-trouble-shooting.md").write_text(
            "# TROUBLE SHOOTING\n*Page 10*\nCheck voltage at TP28 and TP29\n• TP28 - 18.4V\n• TP280 - ignore\n")
        result = server.locate_component("manual", "TP28")
        self.assertIn("## Manual Text References", result[0].text)
        self.assertIn("TP28 - 18.4V", result[0].text)
        self.assertNotIn("TP280", result[0].text)
        self.assertEqual(result[1].type, "image")
        # A designator with no sidecar hit still reports its text mentions
        missing = server.locate_component("manual", "TP29")
        self.assertIn("Manual text mentioning TP29", missing[0].text)

    def test_ic_pinout_maps_designator_to_part_number_and_returns_both_views(self):
        table = self.manual / "voltage-adjustment-p013.png"
        Image.new("L", (300, 300), 255).save(table)
        self._sidecar(self.schematic, [("IC201", [0.3, 0.3, 0.36, 0.33])])
        self._sidecar(table, [("AN6680", [0.6, 0.2, 0.7, 0.23])])
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List\n| Designator | Description | Part No. |\n| --- | --- | --- |\n"
            "| IC201 | AN6680 | Integrated Circuit |\n")
        (self.manual / "11-adjustment.md").write_text("# ADJUSTMENT\nIC201 (AN6680) pin 9 VCC 10.2V\n")
        by_designator = server.ic_pinout("manual", "IC201")
        self.assertIn("Part number(s) from parts list: AN6680", by_designator[0].text)
        self.assertIn("pin 9 VCC 10.2V", by_designator[0].text)
        self.assertEqual([item.type for item in by_designator[1:]], ["image", "image"])
        by_part = server.ic_pinout("manual", "AN6680")
        self.assertIn("Designator(s) from parts list: IC201", by_part[0].text)
        self.assertEqual(len(by_part), 3)


class ModelTierUsageTests(ManualFixture):
    def test_netlist_pass_one_uses_analysis_model_and_prompt_requests_test_points(self):
        with patch.object(server, "_vision_call", return_value="R101 VCC GND 100") as call:
            server.generate_netlist("manual", "AWH-046", save_json=False)
        pass_one = [c for c in call.call_args_list if c.args[2].startswith("You are an expert")]
        self.assertTrue(pass_one)
        self.assertTrue(all(c.kwargs.get("model") == "test-analysis-model" for c in pass_one))
        with patch.object(server, "_vision_call", return_value="Analysis body") as call:
            server.analyze_schematic("manual", "AWH-046", page=1)
        self.assertIn("**Test Points**", call.call_args.args[2])


if __name__ == "__main__":
    unittest.main()